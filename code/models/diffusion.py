"""
DDPM / DDIM 扩散过程工具
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def make_beta_schedule(schedule="linear", n_timesteps=1000, start=1e-4, end=0.02):
    """创建扩散过程的 beta 序列"""
    if schedule == "linear":
        betas = torch.linspace(start, end, n_timesteps, dtype=torch.float64)
    elif schedule == "cosine":
        s = 0.008
        steps = n_timesteps + 1
        x = torch.linspace(0, n_timesteps, steps, dtype=torch.float64)
        alphas_cumprod = torch.cos(((x / n_timesteps) + s) / (1 + s) * np.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1 - alphas_cumprod[1:] / alphas_cumprod[:-1]
        betas = torch.clamp(betas, max=0.999)
    else:
        raise ValueError(f"Unknown schedule: {schedule}")

    return betas.float()


class GaussianDiffusion:
    """
    DDPM 扩散过程工具类
    支持训练时的噪声添加和推理时的DDIM采样
    """

    def __init__(self, betas, device="cpu"):
        self.betas = betas.to(device)
        self.n_timesteps = len(betas)

        alphas = 1.0 - self.betas
        self.alphas_cumprod = torch.cumprod(alphas, dim=0)
        self.alphas_cumprod_prev = F.pad(self.alphas_cumprod[:-1], (1, 0), value=1.0)
        self.sqrt_alphas_cumprod = torch.sqrt(self.alphas_cumprod)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - self.alphas_cumprod)
        self.sqrt_recip_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod)
        self.sqrt_recipm1_alphas_cumprod = torch.sqrt(1.0 / self.alphas_cumprod - 1)

        # DDIM 需要的后验方差
        self.posterior_variance = (
            self.betas * (1.0 - self.alphas_cumprod_prev) / (1.0 - self.alphas_cumprod)
        )

        self.device = device

    def q_sample(self, x_start, t, noise=None):
        """
        前向扩散：给定干净数据 x_start，在时间步 t 添加噪声
        x_t = sqrt(alpha_cumprod_t) * x_start + sqrt(1 - alpha_cumprod_t) * noise
        """
        if noise is None:
            noise = torch.randn_like(x_start)

        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_one_minus_alpha = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1)

        return sqrt_alpha * x_start + sqrt_one_minus_alpha * noise, noise

    def predict_start_from_noise(self, x_t, t, noise_pred):
        """从噪声预测反推 x_0"""
        sqrt_recip_alpha = self.sqrt_recip_alphas_cumprod[t].view(-1, 1, 1)
        sqrt_recipm1 = self.sqrt_recipm1_alphas_cumprod[t].view(-1, 1, 1)
        return sqrt_recip_alpha * x_t - sqrt_recipm1 * noise_pred

    def p_mean_variance(self, model, x_t, t, context, clip_denoised=True):
        """预测 x_{t-1} 的均值和方差"""
        noise_pred = model(x_t, t, context)
        x_recon = self.predict_start_from_noise(x_t, t, noise_pred)
        if clip_denoised:
            x_recon = torch.clamp(x_recon, -3.0, 3.0)

        model_mean = (
            self.sqrt_alphas_cumprod_prev[t].view(-1, 1, 1) *
            (x_t - self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1) * noise_pred) /
            self.sqrt_alphas_cumprod[t].view(-1, 1, 1).clamp(min=1e-8)
        )
        model_mean = model_mean + (
            self.betas[t].view(-1, 1, 1) /
            self.sqrt_alphas_cumprod[t].view(-1, 1, 1).clamp(min=1e-8)
        ) * x_recon  # 更稳定的版本

        model_log_variance = torch.log(
            self.posterior_variance[t].view(-1, 1, 1).clamp(min=1e-20)
        )
        return model_mean, model_log_variance, x_recon

    @torch.no_grad()
    def ddim_sample(self, model, shape, context, ddim_steps=50, eta=0.0):
        """
        DDIM 采样：从纯噪声生成数据

        使用跳步策略加速采样。eta=0 为确定性DDIM，eta>0 引入随机性。
        """
        device = self.device
        batch_size = shape[0]

        # DDIM 时间步选择：从 T 均匀跳步到 0
        step_ratio = self.n_timesteps // ddim_steps
        times = torch.arange(
            self.n_timesteps - 1, -1, -step_ratio, device=device, dtype=torch.long
        )[:ddim_steps]
        # times: [999, 979, 959, ..., 19] (ddim_steps个元素)
        # 添加 t=0 作为最后一步
        times = torch.cat([times, torch.tensor([0], device=device, dtype=torch.long)])

        # 初始噪声 x_T
        x_t = torch.randn(shape, device=device)

        for i in range(len(times) - 1):
            t_now = times[i]
            t_next = times[i + 1]

            t_now_batch = t_now.unsqueeze(0).expand(batch_size)
            t_next_batch = t_next.unsqueeze(0).expand(batch_size)

            noise_pred = model(x_t, t_now_batch, context)

            # 预测 x_0
            x_0_pred = self.predict_start_from_noise(x_t, t_now_batch, noise_pred)

            # 获取 alpha 值
            alpha_now = self.alphas_cumprod[t_now]
            # t_next=0 时用 1.0（完全去噪）
            alpha_next = torch.tensor(1.0, device=device) if t_next == 0 else self.alphas_cumprod[t_next]

            if eta > 0:
                # 随机性 DDIM
                sigma = eta * torch.sqrt(
                    (1 - alpha_next) / (1 - alpha_now).clamp(min=1e-8)
                ) * torch.sqrt(1 - alpha_now / alpha_next.clamp(min=1e-8))

                c = torch.sqrt(1 - alpha_next - sigma**2).clamp(min=0)
                noise = torch.randn_like(x_t)
                x_t = torch.sqrt(alpha_next) * x_0_pred + c * noise_pred + sigma * noise
            else:
                # 确定性 DDIM
                x_t = torch.sqrt(alpha_next) * x_0_pred
                x_t = x_t + torch.sqrt(1 - alpha_next) * noise_pred

        return x_t

    @torch.no_grad()
    def ddpm_sample(self, model, shape, context, verbose=False):
        """
        标准 DDPM 采样（逐步去噪）
        """
        device = self.device
        batch_size = shape[0]
        x_t = torch.randn(shape, device=device)

        timesteps = list(range(self.n_timesteps))[::-1]
        if verbose:
            from tqdm import tqdm
            timesteps = tqdm(timesteps, desc="DDPM sampling")

        for t in timesteps:
            t_batch = torch.full((batch_size,), t, device=device, dtype=torch.long)
            noise_pred = model(x_t, t_batch, context)

            alpha = self.alphas_cumprod[t]
            alpha_prev = self.alphas_cumprod_prev[t]
            beta = self.betas[t]

            # 预测 x_0
            x_0_pred = self.predict_start_from_noise(x_t, t_batch, noise_pred)

            # 计算均值
            coef1 = beta * torch.sqrt(alpha_prev) / (1 - alpha)
            coef2 = (1 - alpha_prev) * torch.sqrt(alpha) / (1 - alpha)
            mean = coef1 * x_0_pred + coef2 * x_t

            # 加噪声（最后一步不加）
            if t > 0:
                noise = torch.randn_like(x_t)
                var = beta * (1 - alpha_prev) / (1 - alpha)
                x_t = mean + torch.sqrt(var.clamp(min=1e-8)) * noise
            else:
                x_t = mean

        return x_t

    def training_loss(self, model, x_start, context):
        """
        计算训练损失
        """
        batch_size = x_start.shape[0]
        t = torch.randint(0, self.n_timesteps, (batch_size,), device=self.device, dtype=torch.long)

        noise = torch.randn_like(x_start)
        x_t, _ = self.q_sample(x_start, t, noise)

        noise_pred = model(x_t, t, context)
        loss = F.mse_loss(noise_pred, noise)
        return loss
