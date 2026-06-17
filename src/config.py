"""项目全局配置。

本模块集中保存多个脚本都会用到的路径、训练超参数、模型超参数和推理生成参数。
把这些配置放在同一个文件里，可以避免在 `process.py`、`train.py`、`predict.py` 等模块中重复写硬编码常量。
"""

# 路径参数
from pathlib import Path

ROOT_DIR = Path(__file__).parents[1]

DATA_DIR = ROOT_DIR / 'data'
MODELS_DIR = ROOT_DIR / 'models'
LOGS_DIR = ROOT_DIR / 'logs'

# 训练参数
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
NUM_EPOCHS = 30

# 模型参数
DIM_MODEL = 256
NUM_HEAD = 4
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2
DIM_FEEDFORWARD = 4 * DIM_MODEL

# 生成参数
# 推理阶段最多生成的英文 token 数，避免模型迟迟不输出 <eos> 时陷入无限循环。
MAX_STEPS = 100
