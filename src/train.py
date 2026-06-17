"""模型训练入口。

本模块负责串起完整训练流程：
1. 加载词表和 tokenizer；
2. 创建 Transformer 翻译模型、DataLoader、loss 和 optimizer；
3. 按 epoch 训练模型；
4. 将 loss 写入 TensorBoard，并保存当前最优模型权重。
"""

import time

import torch
from torch.nn import CrossEntropyLoss
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.config import MODELS_DIR, LEARNING_RATE, NUM_EPOCHS, LOGS_DIR
from src.dataset import get_dataloader
from src.model import TranslationModel
from src.tokenizer import ChineseTokenizer, EnglishTokenizer


def train_one_epoch(model, dataloader, zh_tokenizer, en_tokenizer, loss_fn, optimizer, device):
    """训练一个 epoch，并返回该 epoch 的平均 loss。

    Args:
        model: 中译英 Transformer 模型。
        dataloader: 训练集 DataLoader，返回 encoder_inputs、decoder_inputs、labels。
        zh_tokenizer: 中文 tokenizer，用于取得中文 `<pad>` id。
        en_tokenizer: 英文 tokenizer，当前保留为训练接口参数，便于后续扩展目标端 mask。
        loss_fn: 交叉熵损失函数，会忽略英文 `<pad>` 标签。
        optimizer: 参数优化器。
        device: 当前训练设备，通常是 cuda 或 cpu。

    Returns:
        当前 epoch 内所有 batch loss 的平均值。
    """
    model.to(device)
    model.train()

    total_loss = 0

    for encoder_inputs, decoder_inputs, labels in tqdm(dataloader, desc='Training'):
        # encoder_inputs.shape: [batch_size, src_len]，中文源端 id。
        encoder_inputs = encoder_inputs.to(device)
        # decoder_inputs.shape: [batch_size, tgt_len]，英文目标端前缀 id。
        decoder_inputs = decoder_inputs.to(device)
        # labels.shape: [batch_size, tgt_len]，每个位置应该预测的下一个英文 token。
        labels = labels.to(device)

        # 中文 padding mask：True 表示该位置是 <pad>，encoder 和 cross-attention 会忽略这些位置。
        src_key_padding_mask = (encoder_inputs == zh_tokenizer.pad_token_id)

        # decoder 因果 mask：遮住当前位置之后的 token，防止训练时提前看到未来答案。
        tgt_mask = model.transformer.generate_square_subsequent_mask(sz=decoder_inputs.shape[1], device=device)

        outputs = model(
            src=encoder_inputs,
            src_key_padding_mask=src_key_padding_mask,
            tgt=decoder_inputs,
            tgt_mask=tgt_mask
        )
        # outputs.shape: [batch_size, tgt_len, en_vocab_size]

        # CrossEntropyLoss 需要二维 logits 和一维 label：
        # [batch_size, tgt_len, vocab_size] -> [batch_size * tgt_len, vocab_size]
        # [batch_size, tgt_len] -> [batch_size * tgt_len]
        loss = loss_fn(outputs.reshape(-1, outputs.shape[-1]), labels.reshape(-1))

        # 反向传播并更新参数。
        loss.backward()
        optimizer.step()
        optimizer.zero_grad()

        total_loss += loss.item()

    return total_loss / len(dataloader)


def train():
    """执行完整训练流程。"""
    # 自动选择训练设备：有 CUDA 就用 GPU，否则回退到 CPU。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 从预处理阶段生成的词表文件加载 tokenizer。
    zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / 'en_vocab.txt')

    # 根据词表大小和 padding id 创建模型。
    model = TranslationModel(zh_vocab_size=zh_tokenizer.vocab_size, zh_pad_index=zh_tokenizer.pad_token_id,
                             en_vocab_size=en_tokenizer.vocab_size, en_pad_index=en_tokenizer.pad_token_id)

    # 读取训练集 JSONL，并在 collate_fn 中完成 batch padding。
    dataloader = get_dataloader(train=True)

    # 忽略 label 中的英文 <pad>，避免 padding 位置影响 loss。
    loss_fn = CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_id)

    # 使用 Adam 优化模型参数。
    optimizer = Adam(model.parameters(), lr=LEARNING_RATE)

    # TensorBoard writer：每次训练会创建一个按时间命名的日志目录，避免覆盖历史曲线。
    writer = SummaryWriter(log_dir=LOGS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S"))

    # 训练循环：每个 epoch 记录平均 loss，并在 loss 变小时保存最佳模型。
    best_loss = float('inf')
    for epoch in range(1, NUM_EPOCHS + 1):
        print(f'========== Epoch {epoch}/{NUM_EPOCHS} ==========')
        avg_loss = train_one_epoch(model, dataloader, zh_tokenizer, en_tokenizer, loss_fn, optimizer, device)
        print(f'Average Loss: {avg_loss:.4f}')

        # TensorBoard 标量日志，可通过 tensorboard 查看 loss 曲线。
        writer.add_scalar('loss', avg_loss, epoch)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), MODELS_DIR / 'best_model.pt')
            print('Saved best model.')

    writer.close()


if __name__ == '__main__':
    train()
