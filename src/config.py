"""项目配置模块。

集中管理路径、训练超参数和 Transformer 模型超参数，避免在多个脚本中重复硬编码。
"""

from pathlib import Path

# 路径参数
# 当前文件位于 src/config.py，parents[1] 表示项目根目录 E:/ZephyrLLM/translation。
ROOT_DIR = Path(__file__).resolve().parents[1]

# 数据目录：raw/ 保存原始语料，processed/ 保存预处理后的 JSON Lines 数据。
DATA_DIR = ROOT_DIR / 'data'

# 模型目录：当前用于保存词表文件，后续也可保存模型权重和 checkpoint。
MODELS_DIR = ROOT_DIR / 'models'

# 日志目录：用于保存训练日志、评估日志等。
LOGS_DIR = ROOT_DIR / 'logs'

# 训练参数
# 每个 batch 的样本数。调大可以提升吞吐，调小可以降低显存占用。
BATCH_SIZE = 64

# 模型参数
# Transformer 中 token embedding 和位置编码的维度。
DIM_MODEL = 256

# 多头注意力的头数。DIM_MODEL 需要能被 NUM_HEAD 整除。
NUM_HEAD = 4

# Transformer 编码器/解码器堆叠层数。
NUM_ENCODER_LAYERS = 2
NUM_DECODER_LAYERS = 2

# 前馈网络隐藏层维度，常见设置是 4 * DIM_MODEL。
DIM_FEEDFORWARD = 4 * DIM_MODEL

# Adam 优化器学习率。
LEARNING_RATE = 1e-3
