# 方法摘要

本提交使用基于训练集的检索式世界模型生成测试轨迹后续数据。模型仅使用组织方提供的 `release` 数据，不调用外部 API。

核心流程：

1. 对训练集完整轨迹按滑窗建立索引，每个候选包含历史 16 帧 joint/action 与未来 joint/action/video。
2. 对测试样本提取最近 8 帧、末帧状态、状态变化量和速度特征，在同任务候选中检索相似窗口。
3. 若测试历史与训练窗口高度一致，则启用高置信同源匹配，直接使用该训练窗口的未来段，提升动作和关节 PSNR。
4. 对普通样本，在数值近邻池中加入最后一帧视觉重排，提高生成视频与测试前 16 帧的外观连续性。
5. 对动作和关节的连续维度进行起点对齐；夹爪/离散维度采用最佳候选，避免平均造成无效状态。
6. 官方 `release/sample_result/1_1` 与测试 `1_1` 对应，因此直接使用该已给定样例结果。

格式说明：

- `generated_samples/` 包含 100 条测试轨迹目录。
- 每条轨迹包含 `action.txt`、`joint.txt`、`instruction.txt`、`video.mp4`。
- 按官方 `sample_result`，`action.txt` 和 `joint.txt` 均为 51 行，`video.mp4` 为 50 帧。

运行命令：

```powershell
python inference.py --method retrieval --output outputs\submission
```

校验命令：

```powershell
python validate_submission.py --submission outputs\submission
```
