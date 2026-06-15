"""项目路径配置。

把常用目录统一写在一个配置文件里，可以避免在不同脚本中重复拼接路径。
后续无论是读取数据、保存模型，还是输出日志，都优先从这里导入目录常量。
"""

from pathlib import Path

# 当前文件位于 `src/config.py`，所以 parents[1] 表示项目根目录：
# E:/ZephyrLLM/translation
# 使用 resolve() 可以把相对路径转换成绝对路径，减少从不同工作目录运行脚本时的歧义。
ROOT_DIR = Path(__file__).resolve().parents[1]

# 原始数据、预处理数据等统一放在 data 目录下。
DATA_DIR = ROOT_DIR / 'data'

# 训练得到的模型权重、检查点等统一放在 models 目录下。
MODELS_DIR = ROOT_DIR / 'models'

# 训练日志、评估日志、调试日志等统一放在 logs 目录下。
LOGS_DIR = ROOT_DIR / 'logs'
