"""数据预处理脚本。

当前脚本负责读取 Tatoeba 英中平行语料 `cmn.txt`，抽取英文和中文两列，
并按照固定比例划分训练集与测试集。后续可以在这里继续补充清洗、分词、保存文件等步骤。
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR


def process() -> None:
    """读取原始英中平行语料，并划分训练集和测试集。"""

    # cmn.txt 的每一行使用制表符 `\t` 分隔，常见格式是：
    # 英文句子 \t 中文句子 \t 版权/来源信息
    # 当前翻译任务只需要前两列，所以 usecols=[0, 1] 会丢弃第三列来源信息。
    df = pd.read_csv(
        DATA_DIR / 'raw' / 'cmn.txt',
        sep='\t',
        header=None,
        usecols=[0, 1],
        names=['en', 'zh'],
    ).dropna()  # 删除英文或中文为空的样本，避免后续训练时出现缺失值。

    # 将完整数据集划分为训练集和测试集：
    # - train_df：80% 数据，后续用于训练模型；
    # - test_df：20% 数据，后续用于评估模型效果。
    # 当前版本只是完成内存中的划分，还没有把结果保存到 data/processed/。
    train_df, test_df = train_test_split(df, test_size=0.2)

    # 这里临时返回 None。保留变量名是为了明确后续扩展位置，例如：
    # train_df.to_csv(DATA_DIR / 'processed' / 'train.csv', index=False)
    # test_df.to_csv(DATA_DIR / 'processed' / 'test.csv', index=False)
    _ = train_df, test_df


if __name__ == '__main__':
    # 直接运行 `python -m src.process` 时执行一次数据预处理流程。
    process()
