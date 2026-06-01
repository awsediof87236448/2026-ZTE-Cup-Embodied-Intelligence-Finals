"""
验证脚本：端到端测试数据加载、模型训练、推理全流程
使用轻量版模型在CPU上快速验证
"""
import os
import sys
import time
import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    TRAIN_DIR, TEST_DIR, CHECKPOINT_DIR, OUTPUT_DIR,
    ACTION_DIM, HISTORY_FRAMES, PREDICT_FRAMES, ACTION_DIT, SEED
)
from models import (
    GaussianDiffusion, make_beta_schedule,
    ActionDiT, ActionDiTLite, ActionDiTConfig
)
from dataset import (
    load_trajectory, ActionPredictionDataset, get_dataloader,
    inspect_data, get_trajectory_dirs, get_task_id
)


def set_seed(seed=SEED):
    torch.manual_seed(seed)
    np.random.seed(seed)


def test_data_loading():
    """测试1: 数据加载"""
    print("\n" + "=" * 60)
    print("测试1: 数据加载")
    print("=" * 60)

    # 检查数据目录是否存在
    checks = {
        "训练集目录": os.path.exists(TRAIN_DIR),
        "测试集目录": os.path.exists(TEST_DIR),
    }
    for name, exists in checks.items():
        status = "✓" if exists else "✗"
        print(f"  {status} {name}: {TRAIN_DIR if '训练' in name else TEST_DIR}")

    if not checks["训练集目录"] and not checks["测试集目录"]:
        print("\n  数据目录不存在。请确认 release/ 文件夹在正确位置。")
        print(f"  期望: {TRAIN_DIR}")
        print(f"  期望: {TEST_DIR}")
        return False

    # 尝试加载数据
    test_dirs = get_trajectory_dirs(split="test")
    train_dirs = get_trajectory_dirs(split="train")

    print(f"\n  训练轨迹: {len(train_dirs)} 条")
    print(f"  测试轨迹: {len(test_dirs)} 条")

    if test_dirs:
        # 尝试加载第一条测试轨迹
        try:
            data = load_trajectory(test_dirs[0], load_video=False)
            print(f"\n  加载第一条测试轨迹: {test_dirs[0]}")
            print(f"    joint shape: {data['joint'].shape}")
            print(f"    action shape: {data['action'].shape}")
            print(f"    instruction: {data['instruction']}")
            print(f"    task_id: {data['task_id']}")
            print(f"    dir_name: {data['dir_name']}")
            print(f"  ✓ 数据加载成功")
        except Exception as e:
            print(f"  ✗ 数据加载失败: {e}")
            return False
    else:
        print("\n  ✗ 未找到测试数据")
        return False

    # 检查关键数据形态
    if train_dirs:
        data = load_trajectory(train_dirs[0], load_video=False)
        assert data["joint"].shape[1] == ACTION_DIM, \
            f"关节维度错误: {data['joint'].shape[1]} != {ACTION_DIM}"
        assert data["action"].shape[1] == ACTION_DIM, \
            f"动作维度错误: {data['action'].shape[1]} != {ACTION_DIM}"
        print(f"  ✓ 数据维度验证通过")
        print(f"    首条训练轨迹长度: {len(data['joint'])} 帧")

    return True


def test_dataset():
    """测试2: Dataset 和 DataLoader"""
    print("\n" + "=" * 60)
    print("测试2: Dataset 和 DataLoader")
    print("=" * 60)

    try:
        dataset = ActionPredictionDataset(split="train", stride=4, augment=False)
        print(f"  训练样本数: {len(dataset)}")

        if len(dataset) == 0:
            print("  ⚠ 训练样本数为0，检查轨迹长度是否满足16+50帧要求")
            return False

        # 取一个样本检查
        sample = dataset[0]
        print(f"  样本形态:")
        print(f"    hist_joint:  {sample['hist_joint'].shape}  (期望 [16, 26])")
        print(f"    hist_action: {sample['hist_action'].shape}  (期望 [16, 26])")
        print(f"    fut_joint:   {sample['fut_joint'].shape}  (期望 [50, 26])")
        print(f"    fut_action:  {sample['fut_action'].shape}  (期望 [50, 26])")
        print(f"    instruction: {sample['instruction']}")
        print(f"    task_id: {sample['task_id']}")

        # 验证维度
        assert sample['hist_joint'].shape == (16, 26)
        assert sample['hist_action'].shape == (16, 26)
        assert sample['fut_joint'].shape == (50, 26)
        assert sample['fut_action'].shape == (50, 26)
        print(f"  ✓ 样本维度正确")

        # DataLoader
        loader = get_dataloader(split="train", batch_size=4, shuffle=True, stride=4)
        batch = next(iter(loader))
        print(f"  Batch - hist_action: {batch['hist_action'].shape}")
        print(f"  Batch - fut_action:  {batch['fut_action'].shape}")
        print(f"  ✓ DataLoader 工作正常")

    except Exception as e:
        print(f"  ✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False

    return True


def test_model():
    """测试3: 模型前向传播和扩散过程"""
    print("\n" + "=" * 60)
    print("测试3: 模型前向传播")
    print("=" * 60)

    device = torch.device("cpu")
    set_seed(SEED)

    try:
        # 创建轻量版模型
        config = ActionDiTConfig(
            hidden_dim=64,
            num_layers=2,
            num_heads=2,
            action_dim=ACTION_DIM,
            history_frames=HISTORY_FRAMES,
            predict_frames=PREDICT_FRAMES,
        )
        model = ActionDiTLite(hidden_dim=64, num_layers=2, num_heads=2).to(device)
        param_count = sum(p.numel() for p in model.parameters())
        print(f"  模型参数量: {param_count:,}")

        # 构造假数据
        B = 4
        hist_action = torch.randn(B, 16, 26)
        hist_joint = torch.randn(B, 16, 26)
        fut_action = torch.randn(B, 50, 26)
        task_ids = torch.randint(0, 6, (B,))
        t = torch.randint(0, 1000, (B,))

        # 创建扩散过程
        betas = make_beta_schedule(n_timesteps=1000)
        diffusion = GaussianDiffusion(betas, device)

        # 前向扩散
        x_t, noise = diffusion.q_sample(fut_action, t)
        print(f"  扩散: x_t shape = {x_t.shape}, noise shape = {noise.shape}")

        # 模型前向
        context = {
            "hist_action": hist_action,
            "hist_joint": hist_joint,
            "task_ids": task_ids,
        }
        noise_pred = model(x_t, t, context)
        print(f"  模型输出: noise_pred shape = {noise_pred.shape} (期望 [4, 50, 26])")

        assert noise_pred.shape == (B, 50, 26), f"输出形状错误: {noise_pred.shape}"
        print(f"  ✓ 模型前向传播通过")

        # 训练损失计算
        loss = diffusion.training_loss(model, fut_action, context)
        print(f"  训练损失: {loss.item():.4f}")
        assert loss.item() > 0
        print(f"  ✓ 损失计算通过")

        # DDIM 采样（使用空context避免随机性干扰验证）
        print(f"  测试DDIM采样...")
        shape = (1, 50, 26)
        sample_context = {
            "hist_action": hist_action[:1],
            "hist_joint": hist_joint[:1],
            "task_ids": task_ids[:1],
        }
        sample = diffusion.ddim_sample(model, shape, sample_context, ddim_steps=10)
        print(f"  DDIM采样输出: {sample.shape}")
        assert sample.shape == (1, 50, 26)
        print(f"  ✓ DDIM采样通过")

        # 测试训练中的一个step（梯度计算）
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        optimizer.zero_grad()
        loss = diffusion.training_loss(model, fut_action, context)
        loss.backward()
        optimizer.step()
        print(f"  ✓ 训练step通过（含梯度计算）")

        return True

    except Exception as e:
        print(f"  ✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_training_loop():
    """测试4: 小规模训练循环"""
    print("\n" + "=" * 60)
    print("测试4: 小规模训练循环 (5 epochs, lite model)")
    print("=" * 60)

    device = torch.device("cpu")
    set_seed(SEED)

    try:
        # 数据加载。验证只跑一个小子集，避免CPU环境下烟测耗时过长。
        dataset = ActionPredictionDataset(split="train", stride=8, augment=True)
        if len(dataset) < 4:
            print(f"  ⚠ 样本不足 (只有{len(dataset)}个)，跳过训练测试")
            return True

        subset = Subset(dataset, list(range(min(64, len(dataset)))))
        loader = DataLoader(subset, batch_size=4, shuffle=True, num_workers=0)

        # 创建模型
        model = ActionDiTLite(
            hidden_dim=64, num_layers=2, num_heads=2,
            action_dim=ACTION_DIM, history_frames=HISTORY_FRAMES,
            predict_frames=PREDICT_FRAMES,
        ).to(device)

        # 扩散过程
        betas = make_beta_schedule(n_timesteps=100, start=1e-4, end=0.02)
        diffusion = GaussianDiffusion(betas, device)

        # 优化器
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

        print(f"  数据集大小: {len(dataset)} (烟测使用 {len(subset)} 条)")
        print(f"  Batch数: {len(loader)}")

        # 训练2个epoch，覆盖完整反向传播与参数更新。
        model.train()
        losses = []
        t0 = time.time()

        for epoch in range(2):
            epoch_loss = 0.0
            for batch in loader:
                hist_action = batch["hist_action"].to(device)
                hist_joint = batch["hist_joint"].to(device)
                fut_action = batch["fut_action"].to(device)
                task_ids = batch["task_id"].to(device)

                context = {
                    "hist_action": hist_action,
                    "hist_joint": hist_joint,
                    "task_ids": task_ids,
                }

                optimizer.zero_grad()
                loss = diffusion.training_loss(model, fut_action, context)
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            avg_loss = epoch_loss / len(loader)
            losses.append(avg_loss)
            print(f"  Epoch {epoch+1}/2: loss = {avg_loss:.4f}")

        elapsed = time.time() - t0
        print(f"  训练时间: {elapsed:.1f}s")

        # 检查损失是否下降
        if losses[0] > losses[-1]:
            print(f"  ✓ 损失下降: {losses[0]:.4f} → {losses[-1]:.4f}")
        else:
            print(f"  ⚠ 损失未明显下降: {losses}")

        # 保存检查点
        checkpoint_path = os.path.join(CHECKPOINT_DIR, "verify_test.pt")
        torch.save({
            "epoch": 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "loss": losses[-1],
            "config": {
                "hidden_dim": 64,
                "num_layers": 2,
                "num_heads": 2,
                "action_dim": ACTION_DIM,
                "history_frames": HISTORY_FRAMES,
                "predict_frames": PREDICT_FRAMES,
            },
        }, checkpoint_path)
        print(f"  ✓ 检查点保存: {checkpoint_path}")

        # 推理测试
        print(f"\n  测试推理...")
        model.eval()
        with torch.no_grad():
            sample = dataset[0]
            hist_a = sample["hist_action"].unsqueeze(0).to(device)
            hist_j = sample["hist_joint"].unsqueeze(0).to(device)
            tid = torch.tensor([sample["task_id"]], device=device)

            context = {
                "hist_action": hist_a,
                "hist_joint": hist_j,
                "task_ids": tid,
            }

            pred = diffusion.ddim_sample(model, (1, 50, 26), context, ddim_steps=20)
            print(f"  推理输出: {pred.shape}")
            assert pred.shape == (1, 50, 26)
            print(f"  ✓ 推理测试通过")

        return True

    except Exception as e:
        print(f"  ✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_submission_format():
    """测试5: 提交格式验证"""
    print("\n" + "=" * 60)
    print("测试5: 提交格式验证")
    print("=" * 60)

    try:
        from inference import create_submission

        test_dirs = get_trajectory_dirs(split="test")
        if not test_dirs:
            print("  ✗ 无测试数据")
            return False

        # 用随机动作模拟预测
        pred_actions = np.random.randn(50, 26).astype(np.float32) * 0.01

        out_dir = create_submission(test_dirs[0], pred_actions, os.path.join(OUTPUT_DIR, "verify"))

        # 检查生成的文件
        files_to_check = ["action.txt", "joint.txt", "instruction.txt", "video.mp4"]
        for fname in files_to_check:
            fpath = os.path.join(out_dir, fname)
            exists = os.path.exists(fpath)
            status = "✓" if exists else "✗"
            print(f"  {status} {fname}")

        # 检查 action.txt 格式
        import pandas as pd
        action_path = os.path.join(out_dir, "action.txt")
        df = pd.read_csv(action_path)
        print(f"  action.txt: {df.shape[0]}行 × {df.shape[1]}列")
        assert df.shape[0] == 51, f"行数错误: {df.shape[0]} != 51"
        assert df.shape[1] == 27, f"列数错误: {df.shape[1]} != 27 (1 index + 26 dims)"
        print(f"  ✓ 提交格式验证通过")

        return True

    except Exception as e:
        print(f"  ✗ 失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    print("=" * 60)
    print("ZTE Embodied AI Competition - 代码验证")
    print("=" * 60)
    print(f"Python: {sys.version}")
    print(f"PyTorch: {torch.__version__}")
    print(f"Seed: {SEED}")

    set_seed(SEED)

    tests = [
        ("数据加载", test_data_loading),
        ("Dataset & DataLoader", test_dataset),
        ("模型前向传播", test_model),
        ("训练循环", test_training_loop),
        ("提交格式", test_submission_format),
    ]

    results = {}
    for test_name, test_fn in tests:
        try:
            passed = test_fn()
            results[test_name] = "✓ PASSED" if passed else "✗ FAILED"
        except Exception as e:
            results[test_name] = f"✗ ERROR: {e}"
            import traceback
            traceback.print_exc()

    # 汇总
    print("\n" + "=" * 60)
    print("验证结果汇总")
    print("=" * 60)
    for test_name, result in results.items():
        print(f"  {result:20s} | {test_name}")

    passed_count = sum(1 for v in results.values() if "PASSED" in v)
    total_count = len(results)
    print(f"\n{passed_count}/{total_count} 项测试通过")


if __name__ == "__main__":
    main()
