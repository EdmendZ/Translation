"""翻译数据集与 DataLoader 构建模块。

本模块读取 `process.py` 生成的 JSON Lines 文件。每一行是一条已经编码好的样本：

{"zh": [中文 token id...], "en": [英文 token id...]}

其中：
- `zh` 是编码器输入序列；
- `en` 是目标端完整序列，通常包含 `<sos>` 和 `<eos>`。

Dataset 会把英文目标端右移，生成 Transformer 训练需要的：
- decoder_input = en[:-1]
- label = en[1:]
"""

import pandas as pd
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset, DataLoader

from src.config import DATA_DIR, BATCH_SIZE


class TranslationDataset(Dataset):
    """已经编码好的英中翻译数据集。

    数据文件必须是 JSON Lines 格式，并且每行都包含：
    - `zh`: 中文整数 id 列表；
    - `en`: 英文整数 id 列表。
    """

    def __init__(self, data_file: str):
        """加载 JSON Lines 数据文件。

        Args:
            data_file: `data/processed/train.jsonl` 或 `data/processed/test.jsonl`。
        """
        # 读取后转换成 list[dict]，便于 __getitem__ 按下标取单条样本。
        # 示例：[{'en': [2, 10, 11, 3], 'zh': [5, 6, 7]}]
        self.data = pd.read_json(data_file, orient='records', lines=True).to_dict(orient='records')

    def __len__(self):
        """返回样本数量，供 DataLoader 计算 epoch 内的迭代次数。"""
        return len(self.data)

    def __getitem__(self, index):
        """返回单条样本的编码器输入、解码器输入和监督标签。

        英文目标序列已经在 `process.py` 中加入 `<sos>` 和 `<eos>`，例如：
        `[<sos>, I, love, you, <eos>]`。

        训练时需要做右移：
        - decoder_input: `[<sos>, I, love, you]`
        - label:         `[I, love, you, <eos>]`
        """
        line = self.data[index]

        # 中文源端序列直接输入 Transformer encoder。
        encoder_input = torch.tensor(line['zh'], dtype=torch.long)

        # 英文目标端右移：前 n-1 个 token 作为 decoder 输入，后 n-1 个 token 作为预测目标。
        decoder_input = torch.tensor(line['en'][:-1], dtype=torch.long)
        label = torch.tensor(line['en'][1:], dtype=torch.long)

        return encoder_input, decoder_input, label


def collate_fn(batch):
    """把一个 batch 内的变长序列 padding 成等长张量。

    `pad_sequence(..., batch_first=True)` 会输出形状：
    `[batch_size, max_seq_len]`。

    当前 padding_value 都使用 0，因为词表中 `<pad>` 位于第 0 位，
    训练损失函数也会通过 `ignore_index=en_tokenizer.pad_token_id` 忽略英文标签里的 padding。
    """
    encoder_inputs = [example[0] for example in batch]
    decoder_inputs = [example[1] for example in batch]
    labels = [example[2] for example in batch]

    encoder_inputs_tensor = pad_sequence(encoder_inputs, batch_first=True, padding_value=0)
    decoder_inputs_tensor = pad_sequence(decoder_inputs, batch_first=True, padding_value=0)
    labels_tensor = pad_sequence(labels, batch_first=True, padding_value=0)

    return encoder_inputs_tensor, decoder_inputs_tensor, labels_tensor


def get_dataloader(train: bool = True):
    """创建训练集或测试集 DataLoader。

    Args:
        train: 为 True 时读取 `train.jsonl`，否则读取 `test.jsonl`。

    Returns:
        使用 `BATCH_SIZE` 组 batch，并通过 `collate_fn` 动态 padding 的 DataLoader。
    """
    data_file = str(DATA_DIR / 'processed' / ('train.jsonl' if train else 'test.jsonl'))
    dataset = TranslationDataset(data_file)
    return DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)


if __name__ == '__main__':
    train_loader = get_dataloader(train=True)
    for encoder_inputs, decoder_inputs, labels in train_loader:
        print(encoder_inputs, decoder_inputs, labels)
        break
