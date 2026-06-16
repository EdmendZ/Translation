"""数据预处理脚本。

从 Tatoeba 英中平行语料 `data/raw/cmn.txt` 读取英文和中文两列，划分训练集/测试集，
基于训练集构建中英文词表，然后把原始句子编码成整数 token id 序列并保存为 JSON Lines。

输出文件：
- `models/zh_vocab.txt`：中文词表；
- `models/en_vocab.txt`：英文词表；
- `data/processed/train.jsonl`：训练样本，字段 `zh`/`en` 都是整数 id 列表；
- `data/processed/test.jsonl`：测试样本，字段 `zh`/`en` 都是整数 id 列表。
"""

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import DATA_DIR, MODELS_DIR
from src.tokenizer import ChineseTokenizer, EnglishTokenizer


def process():
    """读取原始语料，构建词表，并保存模型训练可直接读取的 id 数据。"""
    # 读取文件。
    # cmn.txt 常见格式为：英文句子 \t 中文句子 \t 来源信息。
    # 当前任务只需要前两列，所以 usecols=[0, 1] 会忽略来源信息列。
    df = pd.read_csv(
        DATA_DIR / 'raw' / 'cmn.txt',
        sep='\t',
        header=None,
        usecols=[0, 1],
        names=['en', 'zh'],
        encoding='utf-8'
    ).dropna()

    # 划分数据集。
    # 训练集用于构建词表和训练模型；测试集只用于评估，避免测试集 token 提前泄漏进词表。
    train_df, test_df = train_test_split(df, test_size=0.2)

    # 基于训练集构建词表。
    # 文件名需要和 train.py 中 from_vocab() 读取的路径保持一致。
    ChineseTokenizer.build_vocab(train_df['zh'].tolist(), MODELS_DIR / 'zh_vocab.txt')
    EnglishTokenizer.build_vocab(train_df['en'].tolist(), MODELS_DIR / 'en_vocab.txt')

    # 从落盘词表重新创建 tokenizer，确保后续编码使用的就是保存到文件中的词表 id。
    zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / 'en_vocab.txt')

    # 处理数据集。
    # 中文是编码器输入，当前不加 <sos>/<eos>；英文是解码器目标端，需要加边界符号，
    # 这样 dataset.py 里 en[:-1] 可以作为 decoder_input，en[1:] 可以作为 label。
    train_df['zh'] = train_df['zh'].apply(lambda x: zh_tokenizer.encode(x, add_sos_eos=False))
    train_df['en'] = train_df['en'].apply(lambda x: en_tokenizer.encode(x, add_sos_eos=True))

    test_df['zh'] = test_df['zh'].apply(lambda x: zh_tokenizer.encode(x, add_sos_eos=False))
    test_df['en'] = test_df['en'].apply(lambda x: en_tokenizer.encode(x, add_sos_eos=True))

    # 保存处理结果。
    # orient='records' + lines=True 表示 JSON Lines：每行一个样本，便于逐行读取和追加处理。
    train_df.to_json(DATA_DIR / 'processed' / 'train.jsonl', orient='records', lines=True)
    test_df.to_json(DATA_DIR / 'processed' / 'test.jsonl', orient='records', lines=True)


if __name__ == '__main__':
    process()
