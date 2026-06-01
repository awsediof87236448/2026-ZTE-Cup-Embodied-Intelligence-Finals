# 2026-中兴捧月-具身智能，决赛代码开源

JSZN-F Embodied Trajectory Generation

本仓库是 2026 中兴捧月具身智能赛题决赛代码开源整理版，面向给定测试轨迹前 16 帧的机器人操作数据，生成后续 50 个时间步的视觉观察、关节状态和动作序列。

默认方法为 **RAG-World: Retrieval-Augmented World Model**。该方法仅使用组织方提供的 `release/train` 数据构建局部轨迹记忆库，不调用外部 API；推理时根据测试样本前 16 帧的 joint/action、指令和视觉外观检索相似训练片段，并通过状态对齐、top-k 融合和视频连续性修正生成结果。

## 赛题交付结构

```text
JSZN-F/
├── code/                    # 可复现代码
│   ├── models/              # Action DiT / Video DiT / diffusion 模型模块
│   ├── config.py            # 路径、数据和模型配置
│   ├── dataset.py           # release 数据读取与滑窗样本构建
│   ├── retrieval_world_model.py
│   ├── inference.py         # 生成提交结果
│   ├── train_action.py      # 可选动作扩散模型训练
│   ├── validate_submission.py
│   ├── verify.py
│   ├── requirements.txt
│   └── README.md            # 代码运行说明
├── generated_samples/       # 100 条生成样本，每条含 action/joint/instruction/video
├── report.pdf               # 技术报告
├── info.md                  # 方法摘要与提交说明
├── 技术文档1.md             # 扩展技术文档（公开脱敏版）
├── NOTICE.md                # 数据、权重和第三方组件说明
├── MANIFEST.md              # 发布包文件清单
└── OPEN_SOURCE_CHECKLIST.md # 开源前审核清单
```

`DB1/` 为答辩资料包，不属于赛题代码提交和开源核心包；`outputs/`、`release/`、`checkpoints/`、虚拟环境和缓存目录不进入发布包。

## 环境安装

建议使用 Python 3.9+。在 `code/` 目录下安装依赖：

```powershell
cd JSZN-F\code
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

运行前需要按以下结构放置官方数据。由于赛题数据版权归组织方所有，开源包不重新分发 `release/`：

```text
JSZN-F/
├── code/
└── release/
    ├── train/
    ├── test/
    └── sample_result/
```

## 生成结果

默认检索式方法无需 checkpoint：

```powershell
cd JSZN-F\code
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe inference.py --method retrieval --output outputs\submission
```

生成结果目录包含 100 条轨迹，每条轨迹包含：

- `action.txt`：51 行，含索引列和 26 维动作。
- `joint.txt`：51 行，含索引列和 26 维关节状态。
- `instruction.txt`：文字指令。
- `video.mp4`：50 帧，1280x720。

## 校验

有官方 `release/test` 时可运行：

```powershell
cd JSZN-F\code
.\.venv\Scripts\python.exe validate_submission.py --submission ..\generated_samples
```

也可先运行端到端烟测：

```powershell
cd JSZN-F\code
$env:PYTHONUTF8='1'
.\.venv\Scripts\python.exe verify.py
```

## 模型权重

赛题说明要求模型权重无需打包上传。当前默认检索式方案不依赖训练 checkpoint；可选 Action DiT 训练产生的 `checkpoints/*.pt` 不进入开源包。如需发布权重，请单独提供下载链接、校验和、训练数据来源和许可证说明。

## 合规说明

- 代码语言：Python，符合赛题限制。
- 数据使用：仅使用组织方提供数据；未包含官方 `release/` 原始数据。
- 外部服务：不调用开源 API 或远程推理服务。
- 预训练模型：代码中保留可选 Video DiT / CLIP 配置，实际默认提交路径为本地检索式生成。
- 大文件：生成样本保留；临时输出、缓存、虚拟环境、checkpoint 和答辩衍生材料不进入核心开源包。
- 技术文档：`技术文档1.md` 已处理为公开脱敏版。

## 许可证

本仓库代码按 `LICENSE` 中的 MIT License 发布。赛题数据、组织方材料、生成样本和第三方模型/库仍受其各自许可证或使用条款约束。
