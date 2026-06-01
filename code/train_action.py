"""
Action DiT 训练脚本
训练动作预测扩散模型
"""
import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from tqdm import tqdm

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    ACTION_DIT, ACTION_DIM, HISTORY_FRAMES, PREDICT_FRAMES,
    CHECKPOINT_DIR, DEVICE, SEED
)
from models import GaussianDiffusion, make_beta_schedule, ActionDiT, ActionDiTConfig
from dataset import ActionPredictionDataset, get_dataloader


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device():
    if DEVICE == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def train_epoch(model, diffusion, dataloader, optimizer, device, epoch):
    """训练一个epoch"""
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(dataloader, desc=f"Epoch {epoch}")
    for batch in pbar:
        # 准备数据
        hist_action = batch["hist_action"].to(device)  # [B, 16, 26]
        hist_joint = batch["hist_joint"].to(device)    # [B, 16, 26]
        fut_action = batch["fut_action"].to(device)     # [B, 50, 26]  (目标)
        task_ids = batch["task_id"].to(device)

        context = {
            "hist_action": hist_action,
            "hist_joint": hist_joint,
            "task_ids": task_ids,
        }

        # 扩散训练损失
        loss = diffusion.training_loss(model, fut_action, context)

        # 反向传播
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        total_loss += loss.item()
        num_batches += 1
        pbar.set_postfix({"loss": f"{loss.item():.4f}"})

    return total_loss / num_batches


@torch.no_grad()
def validate(model, diffusion, dataloader, device):
    """验证"""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        hist_action = batch["hist_action"].to(device)
        hist_joint = batch["hist_joint"].to(device)
        fut_action = batch["fut_action"].to(device)
        task_ids = batch["task_id"].to(device)

        context = {
            "hist_action": hist_action,
            "hist_joint": hist_joint,
            "task_ids": task_ids,
        }

        loss = diffusion.training_loss(model, fut_action, context)
        total_loss += loss.item()
        num_batches += 1

    return total_loss / num_batches


def main():
    parser = argparse.ArgumentParser(description="Train Action DiT")
    parser.add_argument("--epochs", type=int, default=ACTION_DIT["num_epochs"])
    parser.add_argument("--batch_size", type=int, default=ACTION_DIT["batch_size"])
    parser.add_argument("--lr", type=float, default=ACTION_DIT["learning_rate"])
    parser.add_argument("--lite", action="store_true", help="使用轻量版模型")
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--resume", type=str, default=None, help="恢复训练checkpoint路径")
    args = parser.parse_args()

    set_seed(SEED)
    device = torch.device(args.device) if args.device else get_device()
    print(f"使用设备: {device}")

    # 创建模型
    if args.lite:
        print("使用轻量版 Action DiT")
        config = ActionDiTConfig(
            hidden_dim=128, num_layers=4, num_heads=4,
            action_dim=ACTION_DIM, history_frames=HISTORY_FRAMES,
            predict_frames=PREDICT_FRAMES,
        )
    else:
        config = ActionDiTConfig(
            hidden_dim=ACTION_DIT["hidden_dim"],
            num_layers=ACTION_DIT["num_layers"],
            num_heads=ACTION_DIT["num_heads"],
            action_dim=ACTION_DIM,
            history_frames=HISTORY_FRAMES,
            predict_frames=PREDICT_FRAMES,
        )

    model = ActionDiT(config).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"模型参数量: {param_count:,}")

    # 创建扩散过程
    betas = make_beta_schedule(
        schedule="cosine",
        n_timesteps=ACTION_DIT["diffusion_steps"],
        start=ACTION_DIT["beta_start"],
        end=ACTION_DIT["beta_end"],
    )
    diffusion = GaussianDiffusion(betas, device)

    # 优化器和学习率调度器
    optimizer = AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=ACTION_DIT["weight_decay"],
    )

    warmup_epochs = min(max(1, ACTION_DIT["warmup_steps"]), max(1, args.epochs - 1))
    warmup_scheduler = LinearLR(
        optimizer, start_factor=0.1, total_iters=warmup_epochs
    )
    cosine_scheduler = CosineAnnealingLR(
        optimizer, T_max=max(1, args.epochs - warmup_epochs)
    )
    scheduler = SequentialLR(
        optimizer,
        schedulers=[warmup_scheduler, cosine_scheduler],
        milestones=[warmup_epochs],
    )

    # 恢复训练
    start_epoch = 0
    if args.resume and os.path.exists(args.resume):
        checkpoint = torch.load(args.resume, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint["epoch"] + 1
        print(f"从 Epoch {start_epoch} 恢复训练")

    # 数据加载
    train_loader = get_dataloader(
        split="train",
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        stride=2,
    )
    val_loader = get_dataloader(
        split="train",
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        stride=10,  # 验证时稀疏采样
    )

    print(f"训练样本数: {len(train_loader.dataset)}")
    print(f"验证样本数: {len(val_loader.dataset)}")

    # 训练循环
    best_loss = float("inf")
    history = {"train_loss": [], "val_loss": []}

    for epoch in range(start_epoch, args.epochs):
        train_loss = train_epoch(model, diffusion, train_loader, optimizer, device, epoch)
        val_loss = validate(model, diffusion, val_loader, device)

        scheduler.step()
        current_lr = scheduler.get_last_lr()[0]

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)

        print(f"Epoch {epoch:3d} | Train Loss: {train_loss:.6f} | "
              f"Val Loss: {val_loss:.6f} | LR: {current_lr:.2e}")

        # 保存最佳模型
        if val_loss < best_loss:
            best_loss = val_loss
            checkpoint_path = os.path.join(CHECKPOINT_DIR, "action_dit_best.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": val_loss,
                "config": {
                    "hidden_dim": config.hidden_dim,
                    "num_layers": config.num_layers,
                    "num_heads": config.num_heads,
                    "action_dim": ACTION_DIM,
                    "history_frames": HISTORY_FRAMES,
                    "predict_frames": PREDICT_FRAMES,
                },
            }, checkpoint_path)
            print(f"  -> 保存最佳模型: {checkpoint_path}")

        # 定期保存
        if epoch % 20 == 0:
            checkpoint_path = os.path.join(CHECKPOINT_DIR, f"action_dit_epoch_{epoch}.pt")
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": val_loss,
                "config": {
                    "hidden_dim": config.hidden_dim,
                    "num_layers": config.num_layers,
                    "num_heads": config.num_heads,
                    "action_dim": ACTION_DIM,
                    "history_frames": HISTORY_FRAMES,
                    "predict_frames": PREDICT_FRAMES,
                },
            }, checkpoint_path)

    # 保存训练历史
    with open(os.path.join(CHECKPOINT_DIR, "training_history.json"), "w") as f:
        json.dump(history, f)

    print(f"\n训练完成！最佳验证损失: {best_loss:.6f}")


if __name__ == "__main__":
    main()
