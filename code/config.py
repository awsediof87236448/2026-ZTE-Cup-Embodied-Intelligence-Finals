"""
全局配置文件
"""
import os

# ============ 路径配置 ============
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RELEASE_DIR = os.path.join(os.path.dirname(BASE_DIR), "release")

TRAIN_DIR = os.path.join(RELEASE_DIR, "train")
TEST_DIR = os.path.join(RELEASE_DIR, "test")
SAMPLE_DIR = os.path.join(RELEASE_DIR, "sample_result")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
CHECKPOINT_DIR = os.path.join(BASE_DIR, "checkpoints")

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ============ 数据配置 ============
NUM_TASKS = 5
HISTORY_FRAMES = 16          # 输入：前16帧
PREDICT_FRAMES = 50          # 输出：预测后50帧
ACTION_DIM = 26              # 关节/动作维度
IMAGE_SIZE = (720, 1280)     # 原始图像尺寸 (H, W)
IMAGE_SIZE_PROC = (256, 256) # 处理时resize尺寸

# CLIP text encoder 配置
CLIP_MODEL_NAME = "openai/clip-vit-large-patch14"
TEXT_EMBED_DIM = 768

# ============ Action DiT 配置 ============
ACTION_DIT = {
    "hidden_dim": 512,
    "num_layers": 8,
    "num_heads": 8,
    "dropout": 0.1,
    "cond_dim": TEXT_EMBED_DIM + ACTION_DIM,  # text + last action state
    "diffusion_steps": 1000,
    "ddim_steps": 50,           # 推理时DDIM步数
    "beta_start": 1e-4,
    "beta_end": 0.02,
    "learning_rate": 1e-4,
    "batch_size": 32,
    "num_epochs": 200,
    "weight_decay": 1e-5,
    "warmup_steps": 500,
}

# ============ Video DiT 配置 ============
VIDEO_DIT = {
    "model_name": "THUDM/CogVideoX-2b",
    "latent_channels": 16,
    "latent_h": 90,
    "latent_w": 160,
    "fps": 10,
    "num_frames": PREDICT_FRAMES,
    "lora_rank": 64,
    "lora_alpha": 128,
    "learning_rate": 5e-5,
    "batch_size": 1,
    "gradient_accumulation_steps": 8,
    "num_epochs": 50,
    "cfg_weight": 3.0,
}

# ============ 训练配置 ============
DEVICE = "cuda"  # "cuda" or "cpu"
SEED = 42
NUM_WORKERS = 4

# 数据增强
AUGMENTATION = {
    "sliding_window_stride": 2,     # 滑动窗口步长
    "random_crop_ratio": (0.9, 1.0),
    "brightness_range": (0.9, 1.1),
    "contrast_range": (0.9, 1.1),
    "hflip_prob": 0.0,              # 不能水平翻转（左右手语义）
}
