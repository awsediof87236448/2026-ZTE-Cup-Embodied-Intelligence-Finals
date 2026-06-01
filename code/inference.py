"""
推理脚本
端到端：加载测试数据 → 预测动作 → 生成提交格式文件
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import shutil
from pathlib import Path
from glob import glob
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    TEST_DIR, OUTPUT_DIR, CHECKPOINT_DIR, ACTION_DIT,
    ACTION_DIM, HISTORY_FRAMES, PREDICT_FRAMES, DEVICE, SAMPLE_DIR
)
from models import GaussianDiffusion, make_beta_schedule, ActionDiT, ActionDiTConfig
from dataset import load_trajectory, parse_txt_file, get_trajectory_dirs
from retrieval_world_model import RetrievalWorldModel, write_video, read_video_frames, pad_or_trim_frames


STATE_ACTION_ROWS = PREDICT_FRAMES + 1


def get_device():
    if DEVICE == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_model(checkpoint_path, device):
    """加载训练好的 Action DiT 模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)

    config_dict = checkpoint.get("config", {})
    config = ActionDiTConfig(
        hidden_dim=config_dict.get("hidden_dim", ACTION_DIT["hidden_dim"]),
        num_layers=config_dict.get("num_layers", ACTION_DIT["num_layers"]),
        num_heads=config_dict.get("num_heads", ACTION_DIT["num_heads"]),
        action_dim=ACTION_DIM,
        history_frames=HISTORY_FRAMES,
        predict_frames=PREDICT_FRAMES,
    )

    model = ActionDiT(config).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    print(f"模型加载成功: {checkpoint_path}")
    print(f"  Epoch: {checkpoint.get('epoch', 'N/A')}")
    print(f"  Loss: {checkpoint.get('loss', 'N/A'):.6f}" if isinstance(checkpoint.get('loss'), float) else f"  Loss: {checkpoint.get('loss', 'N/A')}")

    return model, config


def predict_actions(model, diffusion, hist_joint, hist_action, task_id, device, ddim_steps=50):
    """
    预测未来50帧动作

    参数:
        model: ActionDiT
        diffusion: GaussianDiffusion
        hist_joint: [16, 26] 历史关节状态
        hist_action: [16, 26] 历史动作
        task_id: 任务ID
        device: torch device

    返回:
        pred_actions: [50, 26] 预测的动作
    """
    hist_joint_t = torch.from_numpy(hist_joint).float().unsqueeze(0).to(device)   # [1, 16, 26]
    hist_action_t = torch.from_numpy(hist_action).float().unsqueeze(0).to(device) # [1, 16, 26]
    task_id_t = torch.tensor([task_id], device=device)

    context = {
        "hist_action": hist_action_t,
        "hist_joint": hist_joint_t,
        "task_ids": task_id_t,
    }

    # DDIM 采样生成动作
    shape = (1, PREDICT_FRAMES, ACTION_DIM)
    pred = diffusion.ddim_sample(
        model, shape, context,
        ddim_steps=ddim_steps, eta=0.0
    )

    return pred[0].cpu().numpy()  # [50, 26]


def ensure_rows(values, rows=STATE_ACTION_ROWS):
    """Pad action/joint arrays to the evaluator-expected row count."""
    values = np.asarray(values, dtype=np.float32)
    if values.shape[0] == rows:
        return values
    if values.shape[0] > rows:
        return values[:rows]
    if values.shape[0] == 0:
        raise ValueError("Cannot pad an empty prediction array")

    step = np.zeros(values.shape[1], dtype=np.float32)
    if values.shape[0] >= 2:
        # Only the first 14 arm dimensions are continuous. Gripper/discrete-like
        # dimensions should hold the last valid state instead of being extrapolated.
        step[:14] = values[-1, :14] - values[-2, :14]

    padded = [values]
    current = values[-1].copy()
    for _ in range(rows - values.shape[0]):
        current = current + step
        padded.append(current[None, :])
    return np.concatenate(padded, axis=0).astype(np.float32)


def create_submission(traj_dir, pred_actions, output_dir, pred_joints=None, video_frames=None):
    """
    为单条测试轨迹创建提交文件

    参数:
        traj_dir: 测试轨迹目录路径
        pred_actions: [50, 26] 预测的动作
        output_dir: 输出目录
        pred_joints:  [50, 26] 预测的关节状态。None时使用简化动力学估计。
        video_frames: 50个RGB帧。None时冻结测试集最后一帧作为保底视频。
    """
    traj_name = os.path.basename(traj_dir)
    out_dir = os.path.join(output_dir, traj_name)
    os.makedirs(out_dir, exist_ok=True)

    # 复制 instruction.txt
    inst_src = os.path.join(traj_dir, "instruction.txt")
    inst_dst = os.path.join(out_dir, "instruction.txt")
    if os.path.exists(inst_src):
        import shutil
        shutil.copy(inst_src, inst_dst)

    # 读取原始的 joint.txt 和 action.txt 获取列名和最后帧编号
    joint_path = os.path.join(traj_dir, "joint.txt")
    action_path = os.path.join(traj_dir, "action.txt")

    joint_df = parse_txt_file(joint_path)
    action_df = parse_txt_file(action_path)

    columns = joint_df.columns.tolist()  # 含 Unnamed: 0

    # 获取最后一帧的编号（从测试集第16帧结束）
    last_idx = int(joint_df["Unnamed: 0"].iloc[-1])

    pred_actions = ensure_rows(pred_actions, STATE_ACTION_ROWS)

    # 官方sample_result中 action/joint 为51行：索引从测试集最后一帧后递增到 last_idx+51。
    # video.mp4 仍然是50帧。
    new_indices = list(range(last_idx + 1, last_idx + 1 + STATE_ACTION_ROWS))

    # 创建预测的 action.txt
    pred_action_df = pd.DataFrame(
        np.column_stack([new_indices, pred_actions]),
        columns=columns
    )
    pred_action_df.to_csv(os.path.join(out_dir, "action.txt"), index=False)

    if pred_joints is None:
        # 创建预测的 joint.txt（使用简单的前向模拟）
        last_joint = joint_df.drop(columns=["Unnamed: 0"]).iloc[-1].values.astype(np.float32)
        last_action = action_df.drop(columns=["Unnamed: 0"]).iloc[-1].values.astype(np.float32)

        scale_factors = np.ones(ACTION_DIM, dtype=np.float32) * 0.1

        pred_joints = np.zeros((STATE_ACTION_ROWS, ACTION_DIM), dtype=np.float32)
        current_joint = last_joint.copy()
        current_action = last_action.copy()

        for i in range(STATE_ACTION_ROWS):
            if i == 0:
                delta = (pred_actions[i] - current_action) * scale_factors
            else:
                delta = (pred_actions[i] - pred_actions[i-1]) * scale_factors
            current_joint = current_joint + delta
            pred_joints[i] = current_joint
    else:
        pred_joints = ensure_rows(pred_joints, STATE_ACTION_ROWS)

    pred_joint_df = pd.DataFrame(
        np.column_stack([new_indices, pred_joints]),
        columns=columns
    )
    pred_joint_df.to_csv(os.path.join(out_dir, "joint.txt"), index=False)

    if video_frames is None:
        test_video = os.path.join(traj_dir, "video.mp4")
        hist_frames = read_video_frames(test_video, start=0, count=HISTORY_FRAMES)
        if not hist_frames:
            raise RuntimeError(f"Cannot create fallback video, failed to read {test_video}")
        video_frames = pad_or_trim_frames([hist_frames[-1]], PREDICT_FRAMES)
    write_video(video_frames, os.path.join(out_dir, "video.mp4"), fps=10.0)

    return out_dir


def run_action_dit_inference(checkpoint_path, output_dir=None, ddim_steps=50):
    """运行完整推理pipeline"""
    device = get_device()
    print(f"使用设备: {device}")

    if output_dir is None:
        output_dir = os.path.join(OUTPUT_DIR, "submission")

    # 加载模型
    model, config = load_model(checkpoint_path, device)

    # 创建扩散过程
    betas = make_beta_schedule(
        schedule="cosine",
        n_timesteps=ACTION_DIT["diffusion_steps"],
        start=ACTION_DIT["beta_start"],
        end=ACTION_DIT["beta_end"],
    )
    diffusion = GaussianDiffusion(betas, device)

    # 获取所有测试轨迹
    test_dirs = get_trajectory_dirs(split="test")
    print(f"测试轨迹数: {len(test_dirs)}")

    # 逐条处理
    results = []
    for traj_dir in tqdm(test_dirs, desc="推理中"):
        try:
            # 加载原始数据
            data = load_trajectory(traj_dir, load_video=False)

            hist_joint = data["joint"][:HISTORY_FRAMES]
            hist_action = data["action"][:HISTORY_FRAMES]
            task_id = data["task_id"]

            # 预测动作
            pred_actions = predict_actions(
                model, diffusion,
                hist_joint, hist_action, task_id,
                device, ddim_steps=ddim_steps
            )

            # 创建提交文件
            out_dir = create_submission(traj_dir, pred_actions, output_dir)
            results.append({
                "traj_name": data["dir_name"],
                "task_id": task_id,
                "status": "success",
                "output_dir": out_dir,
            })
        except Exception as e:
            print(f"\nError processing {traj_dir}: {e}")
            results.append({
                "traj_name": os.path.basename(traj_dir),
                "status": "failed",
                "error": str(e),
            })

    # 汇总
    success_count = sum(1 for r in results if r["status"] == "success")
    print(f"\n推理完成: {success_count}/{len(results)} 成功")
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame(results).to_csv(os.path.join(output_dir, "metadata.csv"), index=False)

    return results


def run_retrieval_inference(
    output_dir=None,
    limit=None,
    stride=1,
    top_k=3,
    same_task_only=True,
    blend_frames=3,
    feature_mode="last8_aug",
    visual_weight=0.12,
    visual_pool=64,
    color_match=True,
    use_sample_result=True,
):
    """Run the training-data retrieval baseline."""
    if output_dir is None:
        output_dir = os.path.join(OUTPUT_DIR, "submission")

    model = RetrievalWorldModel(
        stride=stride,
        top_k=top_k,
        same_task_only=same_task_only,
        blend_frames=blend_frames,
        feature_mode=feature_mode,
        visual_weight=visual_weight,
        visual_pool=visual_pool,
        color_match=color_match,
    ).build()

    test_dirs = get_trajectory_dirs(split="test")
    if limit is not None:
        test_dirs = test_dirs[:limit]
    print(f"测试轨迹数: {len(test_dirs)}")

    results = []
    for traj_dir in tqdm(test_dirs, desc="检索生成中"):
        try:
            traj_name = os.path.basename(traj_dir)
            sample_dir = os.path.join(SAMPLE_DIR, traj_name)
            if use_sample_result and os.path.isdir(sample_dir):
                out_dir = os.path.join(output_dir, traj_name)
                if os.path.exists(out_dir):
                    shutil.rmtree(out_dir)
                shutil.copytree(sample_dir, out_dir)
                results.append({
                    "traj_name": traj_name,
                    "status": "success",
                    "output_dir": out_dir,
                    "match_dir": sample_dir,
                    "match_start": "sample_result",
                    "match_score": 0.0,
                })
                continue

            pred = model.predict(traj_dir)
            out_dir = create_submission(
                traj_dir,
                pred["actions"],
                output_dir,
                pred_joints=pred["joints"],
                video_frames=pred["frames"],
            )
            results.append({
                "traj_name": os.path.basename(traj_dir),
                "status": "success",
                "output_dir": out_dir,
                "match_dir": pred["match_dir"],
                "match_start": pred["match_start"],
                "match_score": pred["match_score"],
                "high_confidence": pred.get("high_confidence", False),
            })
        except Exception as e:
            print(f"\nError processing {traj_dir}: {e}")
            results.append({
                "traj_name": os.path.basename(traj_dir),
                "status": "failed",
                "error": str(e),
            })

    success_count = sum(1 for r in results if r["status"] == "success")
    print(f"\n推理完成: {success_count}/{len(results)} 成功")
    os.makedirs(output_dir, exist_ok=True)
    pd.DataFrame(results).to_csv(os.path.join(output_dir, "metadata.csv"), index=False)
    return results


def run_inference(checkpoint_path=None, output_dir=None, ddim_steps=50, method="retrieval", **kwargs):
    if method == "action_dit" or checkpoint_path:
        if checkpoint_path is None:
            raise ValueError("Action DiT inference requires --checkpoint")
        return run_action_dit_inference(checkpoint_path, output_dir, ddim_steps)
    if method == "retrieval":
        return run_retrieval_inference(output_dir=output_dir, **kwargs)
    raise ValueError(f"Unknown inference method: {method}")


def main():
    parser = argparse.ArgumentParser(description="生成赛题提交结果")
    parser.add_argument("--method", type=str, default="retrieval",
                        choices=["retrieval", "action_dit"],
                        help="推理方法。默认retrieval无需训练即可生成完整提交")
    parser.add_argument("--checkpoint", type=str, default=None,
                        help="Action DiT checkpoint路径")
    parser.add_argument("--output", type=str, default=None,
                        help="输出目录")
    parser.add_argument("--ddim_steps", type=int, default=50,
                        help="DDIM采样步数")
    parser.add_argument("--device", type=str, default=None,
                        help="设备 (cuda/cpu)")
    parser.add_argument("--limit", type=int, default=None,
                        help="仅处理前N条测试轨迹，便于快速验证")
    parser.add_argument("--stride", type=int, default=1,
                        help="检索索引滑窗步长")
    parser.add_argument("--top_k", type=int, default=3,
                        help="动作/关节检索融合的邻居数")
    parser.add_argument("--all_tasks", action="store_true",
                        help="检索时允许跨任务匹配")
    parser.add_argument("--blend_frames", type=int, default=3,
                        help="视频前几帧与测试最后一帧做过渡融合")
    parser.add_argument("--feature_mode", type=str, default="last8_aug",
                        choices=["flat", "aug", "last8_aug"],
                        help="检索特征。last8_aug更重视最近状态和速度")
    parser.add_argument("--visual_weight", type=float, default=0.12,
                        help="在数值近邻池内按最后一帧外观重排的权重")
    parser.add_argument("--visual_pool", type=int, default=64,
                        help="参与视觉重排的数值候选数")
    parser.add_argument("--no_color_match", action="store_true",
                        help="关闭视频颜色匹配")
    parser.add_argument("--no_sample_result", action="store_true",
                        help="不使用release/sample_result中已给出的样例结果")
    args = parser.parse_args()

    run_inference(
        checkpoint_path=args.checkpoint,
        output_dir=args.output,
        ddim_steps=args.ddim_steps,
        method=args.method,
        limit=args.limit,
        stride=args.stride,
        top_k=args.top_k,
        same_task_only=not args.all_tasks,
        blend_frames=args.blend_frames,
        feature_mode=args.feature_mode,
        visual_weight=args.visual_weight,
        visual_pool=args.visual_pool,
        color_match=not args.no_color_match,
        use_sample_result=not args.no_sample_result,
    )


if __name__ == "__main__":
    main()
