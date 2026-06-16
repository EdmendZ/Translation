"""训练入口脚本。

当前训练脚本负责把预处理、数据加载和模型初始化串起来：
1. 根据可用硬件选择 CPU/CUDA；
2. 从 `models/zh_vocab.txt`、`models/en_vocab.txt` 加载 tokenizer；
3. 根据词表大小和 `<pad>` id 创建 `TranslationModel`；
4. 创建训练 DataLoader、损失函数和优化器。

后续可以在本文件继续补充完整训练循环：前向传播、loss 计算、反向传播、参数更新和模型保存。
"""

import torch
from torch.nn import CrossEntropyLoss
from torch.optim import Adam

from src.config import MODELS_DIR, LEARNING_RATE
from src.dataset import get_dataloader
from src.model import TranslationModel
from src.tokenizer import ChineseTokenizer, EnglishTokenizer


def train():
    """初始化训练所需对象。"""
    # 优先使用 CUDA；没有 GPU 时自动退回 CPU。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 加载预处理阶段生成的词表。
    zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / 'en_vocab.txt')

    # 词表大小决定 embedding 的 num_embeddings，pad_token_id 用于 padding 相关处理。
    # BaseTokenizer 提供了 vocab_size 和 __len__()，这里使用显式属性让含义更直接。
    model = TranslationModel(
        zh_vocab_size=zh_tokenizer.vocab_size,
        zh_pad_index=zh_tokenizer.pad_token_id,
        en_vocab_size=en_tokenizer.vocab_size,
        en_pad_index=en_tokenizer.pad_token_id
    ).to(device)

    # 训练数据由 process.py 生成：data/processed/train.jsonl。
    dataloader = get_dataloader()

    # 标签中的 padding id 不参与损失计算，避免模型被迫学习预测 <pad>。
    loss_fn = CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_id)

    # Adam 优化器负责根据反向传播得到的梯度更新模型参数。
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    # 当前函数先完成训练对象初始化，避免未实现训练循环时误以为已经训练完成。
    # 后续训练循环会使用 model、dataloader、loss_fn、optimizer 和 device。
    _ = model, dataloader, loss_fn, optimizer, device


if __name__ == '__main__':
    train()
