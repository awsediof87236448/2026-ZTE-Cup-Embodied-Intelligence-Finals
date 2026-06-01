# 具身智能轨迹生成代码

本项目面向中兴捧月具身智能初赛数据格式，能够基于 `release/test` 的前 16 帧输入生成后续 50 步的：

- `action.txt`
- `joint.txt`
- `instruction.txt`
- `video.mp4`

重要格式细节：官方 `release/sample_result` 的 `action.txt` 和 `joint.txt` 是 51 行，编号从测试集最后一行之后递增 51 个编号；`video.mp4` 是 50 帧。本代码按该真实评测格式输出。

默认方案是无需训练的检索式世界模型：在 `release/train` 中建立滑窗索引，按任务、指令和历史 16 帧 joint/action 相似度检索最相似的训练片段，然后生成动作、关节和视频。该方案完全使用赛题提供数据，运行稳定，适合作为可复现基线。

## 项目结构

```text
project/
├── config.py
├── dataset.py
├── retrieval_world_model.py     # 默认检索式世界模型
├── inference.py                 # 生成提交结果
├── train_action.py              # 可选 Action DiT 训练
├── verify.py                    # 端到端烟测
├── models/
│   ├── diffusion.py
│   ├── action_dit.py
│   └── video_dit.py
├── checkpoints/
└── outputs/
```

## 环境安装

Windows 下建议使用 64 位 Python。若默认 `python` 不可用，可用明确的解释器路径创建虚拟环境：

```powershell
cd JSZN-F\code
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

在当前 Codex 环境中已创建并验证可用：

```powershell
.\.venv\Scripts\python.exe verify.py
```

如果 Windows 控制台因 `✓/✗` 字符报编码错误，请先设置：

```powershell
$env:PYTHONUTF8='1'
```

## 验证

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe verify.py
```

验证项包括数据加载、DataLoader、Action DiT 前向、训练烟测和提交格式检查。当前验证结果为 `5/5` 通过。

## 生成完整提交

默认检索式方法无需 checkpoint：

```powershell
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe inference.py --method retrieval --output outputs\submission
```

输出目录结构：

```text
outputs/submission/
├── 1_1/
│   ├── action.txt
│   ├── joint.txt
│   ├── instruction.txt
│   └── video.mp4
├── ...
└── metadata.csv
```

常用参数：

- `--limit N`：只生成前 N 条，便于快速检查。
- `--stride 1`：训练集检索滑窗步长，越小越细，默认 1。
- `--top_k 3`：动作和关节融合的近邻数，默认 3。
- `--blend_frames 3`：视频开头与测试最后一帧的过渡融合帧数。
- `--feature_mode last8_aug`：默认检索特征，更重视最近 8 帧、末帧状态和速度，适合测试集的中间片段续写。
- `--visual_weight 0.12`：在数值近邻池内按最后一帧外观重排，提高视频连续性。
- `--visual_pool 64`：参与视觉重排的候选数量。
- `--no_color_match`：关闭视频颜色匹配。默认开启，减少候选视频与测试末帧之间的颜色跳变。
- `--all_tasks`：允许跨任务检索，默认只在同任务内检索。

快速烟测示例：

```powershell
.\.venv\Scripts\python.exe inference.py --method retrieval --limit 2 --output outputs\smoke_submission
```

生成后可严格校验格式：

```powershell
.\.venv\Scripts\python.exe validate_submission.py --submission outputs\submission
```

## 可选：训练 Action DiT

动作扩散模型已经修复前向维度问题，可用于动作预测实验：

```powershell
.\.venv\Scripts\python.exe train_action.py --lite --epochs 5 --batch_size 8 --device cpu
```

训练后可加载 checkpoint 运行 Action DiT 推理：

```powershell
.\.venv\Scripts\python.exe inference.py --method action_dit --checkpoint checkpoints\action_dit_best.pt --output outputs\dit_submission
```

Action DiT 路径主要生成动作；视频会使用测试集最后一帧冻结作为保底输出。默认检索式方法会生成真实训练片段检索得到的视频，更适合作为完整赛题基线。
