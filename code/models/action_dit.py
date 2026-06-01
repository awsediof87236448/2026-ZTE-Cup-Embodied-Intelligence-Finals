"""
Action Diffusion Transformer (Action DiT)
用于预测机器人未来动作序列的扩散Transformer模型

架构：
- 编码历史16帧的joint/action + 文本指令为条件上下文
- 使用Transformer Decoder逐步去噪，生成50帧未来动作
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class ActionDiTConfig:
    """Action DiT 模型配置"""
    def __init__(self, **kwargs):
        self.hidden_dim = kwargs.get("hidden_dim", 512)
        self.num_layers = kwargs.get("num_layers", 8)
        self.num_heads = kwargs.get("num_heads", 8)
        self.dropout = kwargs.get("dropout", 0.1)
        self.action_dim = kwargs.get("action_dim", 26)
        self.history_frames = kwargs.get("history_frames", 16)
        self.predict_frames = kwargs.get("predict_frames", 50)
        self.text_embed_dim = kwargs.get("text_embed_dim", 768)
        self.max_text_len = kwargs.get("max_text_len", 77)


class SinusoidalPositionEmbedding(nn.Module):
    """正弦位置编码（用于扩散时间步）"""
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, timesteps):
        device = timesteps.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = timesteps[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class AdaLayerNorm(nn.Module):
    """自适应层归一化：通过时间步嵌入调制"""
    def __init__(self, dim, cond_dim):
        super().__init__()
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.linear = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, dim * 2)
        )

    def forward(self, x, cond):
        scale, shift = self.linear(cond).chunk(2, dim=-1)
        x = self.norm(x)
        if scale.dim() == 2:
            scale = scale.unsqueeze(1)
            shift = shift.unsqueeze(1)
        return x * (1 + scale) + shift


class TransformerBlock(nn.Module):
    """带自适应层归一化的Transformer Block"""
    def __init__(self, dim, num_heads, dropout, cond_dim):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            dim, num_heads, dropout=dropout, batch_first=True
        )
        self.adaln1 = AdaLayerNorm(dim, cond_dim)
        self.adaln2 = AdaLayerNorm(dim, cond_dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x, cond, attn_mask=None):
        # Self-attention with AdaLN
        x_norm = self.adaln1(x, cond)
        attn_out, _ = self.attn(x_norm, x_norm, x_norm, attn_mask=attn_mask)
        x = x + attn_out

        # FFN with AdaLN
        x_norm = self.adaln2(x, cond)
        x = x + self.ffn(x_norm)
        return x


class ActionDiT(nn.Module):
    """
    Action Diffusion Transformer

    输入：
      - x_t: [B, 50, 26]  带噪声的动作序列
      - t: [B]             扩散时间步
      - context: dict {
            "hist_action": [B, 16, 26]  历史16帧动作
            "hist_joint":  [B, 16, 26]  历史16帧关节状态
            "text":        [B, 77, 768] CLIP文本嵌入 (或直接用one-hot task embedding)
        }

    输出：
      - noise_pred: [B, 50, 26]  预测的噪声
    """

    def __init__(self, config: ActionDiTConfig):
        super().__init__()
        self.config = config
        dim = config.hidden_dim
        self.action_dim = config.action_dim
        self.predict_frames = config.predict_frames

        # 时间步嵌入
        self.time_embed = nn.Sequential(
            SinusoidalPositionEmbedding(dim),
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )

        # 输入投影：26维动作 -> hidden_dim
        self.action_proj = nn.Linear(config.action_dim, dim)

        # 位置嵌入（时序位置）
        self.pos_embed = nn.Parameter(torch.randn(1, config.predict_frames, dim) * 0.02)

        # 历史编码器：将16帧历史编码为条件
        self.history_encoder = nn.Sequential(
            nn.Linear(config.action_dim * 2, dim),  # concat(action, joint)
            nn.GELU(),
            nn.Linear(dim, dim),
        )
        self.history_pos_embed = nn.Parameter(
            torch.randn(1, config.history_frames, dim) * 0.02
        )

        # 文本编码器（简化版：用可学习的task embedding替代CLIP encoder，实际使用时替换为CLIP）
        self.text_proj = nn.Sequential(
            nn.Linear(config.text_embed_dim, dim),
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # 通过简单的Task ID Embedding作为文本条件的fallback
        self.task_embed = nn.Embedding(10, config.text_embed_dim)  # 10个任务够用

        # 条件融合
        self.cond_fusion = nn.Sequential(
            nn.Linear(dim * 2, dim),  # history + text
            nn.GELU(),
            nn.Linear(dim, dim),
        )

        # Transformer Blocks
        self.blocks = nn.ModuleList([
            TransformerBlock(dim, config.num_heads, config.dropout, dim)
            for _ in range(config.num_layers)
        ])

        # 输出投影：hidden_dim -> 26维动作
        self.output_proj = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, config.action_dim),
        )

        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=0.5)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def encode_context(self, hist_action, hist_joint, task_ids=None):
        """
        编码条件上下文

        hist_action: [B, 16, 26]
        hist_joint:  [B, 16, 26]
        task_ids:    [B] 任务ID
        """
        B = hist_action.shape[0]
        device = hist_action.device

        # 历史编码
        hist_cat = torch.cat([hist_action, hist_joint], dim=-1)  # [B, 16, 52]
        hist_emb = self.history_encoder(hist_cat)                  # [B, 16, dim]
        hist_emb = hist_emb + self.history_pos_embed[:, :hist_emb.shape[1], :]

        # 均值池化得到全局历史表示
        hist_global = hist_emb.mean(dim=1)  # [B, dim]

        # 文本编码（使用task embedding作为简化版文本表示）
        if task_ids is not None:
            text_raw = self.task_embed(task_ids)  # [B, text_embed_dim]
        else:
            text_raw = torch.zeros(B, self.config.text_embed_dim, device=device)

        text_emb = self.text_proj(text_raw)  # [B, dim]

        # 条件融合
        cond = self.cond_fusion(torch.cat([hist_global, text_emb], dim=-1))  # [B, dim]

        # 扩展到每帧
        cond = cond.unsqueeze(1).expand(-1, self.predict_frames, -1)  # [B, 50, dim]

        # 加入时间步嵌入（在forward中完成）
        return cond

    def forward(self, x_t, t, context):
        """
        x_t:     [B, 50, 26] 带噪声的动作序列
        t:       [B] 扩散时间步
        context: dict {
            "hist_action": [B, 16, 26],
            "hist_joint":  [B, 16, 26],
            "task_ids":    [B] or None,
        }
        """
        B = x_t.shape[0]

        # 编码上下文
        cond = self.encode_context(
            context["hist_action"],
            context["hist_joint"],
            context.get("task_ids", None),
        )  # [B, 50, dim]

        # 时间步嵌入
        t_emb = self.time_embed(t)  # [B, dim]

        # 将 t_emb 融合到 cond 中
        cond = cond + t_emb.unsqueeze(1)

        # 输入投影
        x = self.action_proj(x_t)  # [B, 50, dim]
        x = x + self.pos_embed[:, :self.predict_frames, :]

        # Transformer blocks
        for block in self.blocks:
            x = block(x, cond)

        # 输出投影
        noise_pred = self.output_proj(x)  # [B, 50, 26]

        return noise_pred


# ============ 轻量版模型（用于快速实验/CPU训练）============

class ActionDiTLite(ActionDiT):
    """轻量版 Action DiT：更少的层数和更小的隐藏维度，适合CPU训练"""

    def __init__(self, hidden_dim=128, num_layers=4, num_heads=4, **kwargs):
        config = ActionDiTConfig(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            **kwargs
        )
        super().__init__(config)


# ============ 文本编码工具（使用CLIP）============

def get_text_embedding(text, clip_model, clip_tokenizer, device):
    """获取CLIP文本嵌入"""
    if clip_model is None:
        return None

    tokens = clip_tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=77,
        return_tensors="pt",
    ).to(device)

    with torch.no_grad():
        text_emb = clip_model.get_text_features(**tokens)

    return text_emb  # [B, 768]
