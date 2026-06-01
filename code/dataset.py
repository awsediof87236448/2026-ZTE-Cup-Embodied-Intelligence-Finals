"""
数据加载与预处理模块
读取 train/test 目录下的 joint.txt, action.txt, instruction.txt, video.mp4
"""
import os
import re
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from glob import glob
import imageio
from config import (
    TRAIN_DIR, TEST_DIR, HISTORY_FRAMES, PREDICT_FRAMES,
    ACTION_DIM, IMAGE_SIZE_PROC, NUM_TASKS
)


def parse_txt_file(path):
    """解析 joint.txt / action.txt，返回 DataFrame"""
    return pd.read_csv(path)


def parse_instruction(path):
    """读取指令文本"""
    with open(path, 'r', encoding='utf-8') as f:
        return f.read().strip()


def get_trajectory_dirs(split="train"):
    """获取所有轨迹目录路径列表"""
    base = TRAIN_DIR if split == "train" else TEST_DIR
    if not os.path.exists(base):
        return []
    dirs = sorted(glob(os.path.join(base, "*_*")))
    return dirs


def get_task_id(dir_name):
    """从目录名提取任务 ID（如 '1_16' -> 1）"""
    match = re.match(r"(\d+)_\d+", os.path.basename(dir_name))
    return int(match.group(1)) if match else -1


def load_trajectory(traj_dir, load_video=False):
    """
    加载单条轨迹的所有数据
    返回:
        joint:   [T, 26] 关节状态
        action:  [T, 26] 动作
        instruction: str 指令文本
        video_frames: [T, H, W, C] (仅 load_video=True 时)
    """
    joint_path = os.path.join(traj_dir, "joint.txt")
    action_path = os.path.join(traj_dir, "action.txt")
    inst_path = os.path.join(traj_dir, "instruction.txt")
    video_path = os.path.join(traj_dir, "video.mp4")

    joint = parse_txt_file(joint_path)
    action = parse_txt_file(action_path)
    instruction = parse_instruction(inst_path)

    # 提取数值列（去掉 Unnamed: 0）
    joint_values = joint.drop(columns=["Unnamed: 0"]).values.astype(np.float32)
    action_values = action.drop(columns=["Unnamed: 0"]).values.astype(np.float32)

    result = {
        "joint": joint_values,        # [T, 26]
        "action": action_values,      # [T, 26]
        "instruction": instruction,
        "dir_name": os.path.basename(traj_dir),
        "task_id": get_task_id(traj_dir),
    }

    if load_video and os.path.exists(video_path):
        try:
            reader = imageio.get_reader(video_path)
            frames = []
            for frame in reader:
                frames.append(frame)
            result["video"] = np.array(frames)  # [T, H, W, C]
        except Exception as e:
            print(f"Warning: Failed to load video {video_path}: {e}")
            result["video"] = None

    return result


class ActionPredictionDataset(Dataset):
    """
    动作预测数据集
    从完整轨迹中采样 (16帧历史, 50帧未来) 的片段
    """

    def __init__(self, split="train", stride=2, augment=False):
        self.split = split
        self.stride = stride
        self.augment = augment
        self.samples = []  # [(traj_dir, start_idx), ...]

        base = TRAIN_DIR if split == "train" else TEST_DIR
        if not os.path.exists(base):
            raise FileNotFoundError(f"Data directory not found: {base}")

        traj_dirs = sorted(glob(os.path.join(base, "*_*")))

        for traj_dir in traj_dirs:
            # 快速检查轨迹长度（通过joint.txt行数）
            joint_path = os.path.join(traj_dir, "joint.txt")
            try:
                # 先只读文件行数，避免完整解析
                with open(joint_path) as f:
                    n_lines = sum(1 for _ in f) - 1  # 减去header
            except:
                continue

            total_needed = HISTORY_FRAMES + PREDICT_FRAMES
            if n_lines < total_needed:
                continue

            # 滑动窗口采样
            for start in range(0, n_lines - total_needed + 1, stride):
                self.samples.append((traj_dir, start))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        traj_dir, start = self.samples[idx]
        data = load_trajectory(traj_dir, load_video=False)

        end = start + HISTORY_FRAMES + PREDICT_FRAMES

        # 提取历史 (16帧) 和未来 (50帧)
        hist_joint = data["joint"][start:start + HISTORY_FRAMES]      # [16, 26]
        hist_action = data["action"][start:start + HISTORY_FRAMES]    # [16, 26]
        fut_joint = data["joint"][start + HISTORY_FRAMES:end]         # [50, 26]
        fut_action = data["action"][start + HISTORY_FRAMES:end]       # [50, 26]
        instruction = data["instruction"]
        task_id = data["task_id"]

        # 数据增强（仅训练时）
        if self.augment and self.split == "train":
            hist_joint, hist_action, fut_joint, fut_action = self._augment(
                hist_joint, hist_action, fut_joint, fut_action
            )

        return {
            "hist_joint": torch.from_numpy(hist_joint),
            "hist_action": torch.from_numpy(hist_action),
            "fut_joint": torch.from_numpy(fut_joint),
            "fut_action": torch.from_numpy(fut_action),
            "instruction": instruction,
            "task_id": task_id,
        }

    def _augment(self, hj, ha, fj, fa):
        """简单的数据增强：添加高斯噪声"""
        if np.random.random() < 0.3:
            noise_scale = np.random.uniform(0, 0.005)
            hj = hj + np.random.randn(*hj.shape).astype(np.float32) * noise_scale
            ha = ha + np.random.randn(*ha.shape).astype(np.float32) * noise_scale
        return hj, ha, fj, fa


def get_dataloader(split="train", batch_size=32, shuffle=True, num_workers=0, stride=2):
    """获取 DataLoader"""
    dataset = ActionPredictionDataset(split=split, stride=stride, augment=(split == "train"))
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=(split == "train"),
    )


def inspect_data():
    """检查数据统计信息（调试用）"""
    print("=" * 60)
    print("数据探索")
    print("=" * 60)

    for split, base in [("train", TRAIN_DIR), ("test", TEST_DIR)]:
        if not os.path.exists(base):
            print(f"\n{split} 目录不存在: {base}")
            continue
        traj_dirs = sorted(glob(os.path.join(base, "*_*")))
        print(f"\n{split}: {len(traj_dirs)} 条轨迹")

        task_counts = {}
        length_stats = []
        for d in traj_dirs:
            tid = get_task_id(d)
            task_counts[tid] = task_counts.get(tid, 0) + 1
            joint_path = os.path.join(d, "joint.txt")
            try:
                with open(joint_path) as f:
                    n = sum(1 for _ in f) - 1
                length_stats.append(n)
            except:
                pass

        for tid in sorted(task_counts):
            print(f"  任务{tid}: {task_counts[tid]} 条")

        if length_stats:
            print(f"  轨迹长度: min={min(length_stats)}, max={max(length_stats)}, "
                  f"mean={np.mean(length_stats):.1f}, median={np.median(length_stats):.1f}")

    print("\n" + "=" * 60)


if __name__ == "__main__":
    inspect_data()
    dataset = ActionPredictionDataset(split="train", stride=2)
    print(f"\n训练样本数: {len(dataset)}")
    sample = dataset[0]
    print(f"样本 - hist_joint: {sample['hist_joint'].shape}, "
          f"fut_action: {sample['fut_action'].shape}, "
          f"instruction: {sample['instruction']}")
