"""Transformer 翻译模型定义。

本模块包含两个核心类：
- `PositionEncoding`：为 token embedding 注入位置信息；
- `TranslationModel`：基于 `torch.nn.Transformer` 搭建中译英序列到序列模型。

张量约定：
- `src` / `tgt` 输入形状为 `[batch_size, seq_len]`，内容是 token id；
- embedding 后形状为 `[batch_size, seq_len, DIM_MODEL]`；
- 模型最终输出形状为 `[batch_size, tgt_len, en_vocab_size]`。
"""

import math

import torch
from torch import nn

from src.config import DIM_MODEL, NUM_HEAD, NUM_ENCODER_LAYERS, NUM_DECODER_LAYERS, DIM_FEEDFORWARD


class PositionEncoding(nn.Module):
    """正弦/余弦位置编码。

    Transformer 的自注意力本身不包含 token 的顺序信息，所以需要把位置编码加到 embedding 上。
    这里使用原始 Transformer 论文中的固定位置编码公式，不参与训练。
    """

    def __init__(self, max_length=500):
        """预先构造最大长度为 `max_length` 的位置编码表。

        Args:
            max_length: 支持的最大序列长度。输入序列长度不能超过该值。
        """
        super().__init__()

        # pe.shape: [max_length, dim_model]
        pe = torch.zeros(size=[max_length, DIM_MODEL], dtype=torch.float)
        for pos in range(max_length):
            for _2i in range(0, DIM_MODEL, 2):
                pe[pos, _2i] = math.sin(pos / (10000 ** (_2i / DIM_MODEL)))
                pe[pos, _2i + 1] = math.cos(pos / (10000 ** (_2i / DIM_MODEL)))

        # register_buffer 表示 pe 是模型状态的一部分，会跟随模型保存/移动设备，
        # 但它不是可训练参数，不会被 optimizer 更新。
        self.register_buffer('pe', pe)

    def forward(self, embed):
        """给 embedding 加上对应长度的位置编码。

        Args:
            embed: token embedding，形状 `[batch_size, seq_len, dim_model]`。

        Returns:
            加入位置编码后的 embedding，形状不变。
        """
        # embed.shape: [batch_size, seq_len, dim_model]
        seq_len = embed.shape[1]

        # part_pe.shape: [seq_len, dim_model]
        # 加到 embed 时会自动广播到 batch 维度。
        part_pe = self.pe[:seq_len, :]

        return embed + part_pe


class TranslationModel(nn.Module):
    """基于 PyTorch Transformer 的中译英模型。

    模型结构：
    中文 token id -> 中文 embedding -> 位置编码 -> Transformer encoder
    英文 decoder input id -> 英文 embedding -> 位置编码 -> Transformer decoder
    decoder 输出 -> Linear -> 英文词表 logits
    """

    def __init__(self, zh_vocab_size, zh_pad_index, en_vocab_size, en_pad_index):
        """初始化翻译模型。

        Args:
            zh_vocab_size: 中文词表大小，用于创建中文 embedding。
            zh_pad_index: 中文 `<pad>` 的 id，embedding 会忽略该位置的梯度更新。
            en_vocab_size: 英文词表大小，也是最终分类层输出维度。
            en_pad_index: 英文 `<pad>` 的 id，embedding 会忽略该位置的梯度更新。
        """
        super().__init__()

        self.transformer = nn.Transformer(
            d_model=DIM_MODEL,
            nhead=NUM_HEAD,
            num_encoder_layers=NUM_ENCODER_LAYERS,
            num_decoder_layers=NUM_DECODER_LAYERS,
            dim_feedforward=DIM_FEEDFORWARD,
            batch_first=True
        )

        # 源端中文 embedding。padding_idx 对应的向量不会参与训练更新。
        self.zh_embedding = nn.Embedding(
            num_embeddings=zh_vocab_size,
            embedding_dim=DIM_MODEL,
            padding_idx=zh_pad_index
        )

        # 目标端英文 embedding。
        self.en_embedding = nn.Embedding(
            num_embeddings=en_vocab_size,
            embedding_dim=DIM_MODEL,
            padding_idx=en_pad_index
        )

        self.position_encoding = PositionEncoding()

        # 把 decoder 的隐藏状态映射到英文词表大小，得到每个位置的 token 分类 logits。
        self.linear = nn.Linear(in_features=DIM_MODEL, out_features=en_vocab_size)

    def forward(self, src, src_key_padding_mask, tgt, tgt_mask):
        """执行一次完整的 encoder-decoder 前向传播。

        Args:
            src: 中文源端 id，形状 `[batch_size, src_len]`。
            src_key_padding_mask: 中文 padding mask，形状 `[batch_size, src_len]`，True 表示 padding。
            tgt: 英文 decoder 输入 id，形状 `[batch_size, tgt_len]`。
            tgt_mask: decoder 自注意力因果 mask，防止当前位置看到未来 token。

        Returns:
            英文词表 logits，形状 `[batch_size, tgt_len, en_vocab_size]`。
        """
        memory = self.encode(src, src_key_padding_mask)
        output = self.decode(memory, tgt, tgt_mask, src_key_padding_mask)
        return output

    def encode(self, src, src_key_padding_mask):
        """编码中文源端序列。"""
        # src.shape: [batch_size, src_len]
        src_embed = self.zh_embedding(src)
        src_embed = self.position_encoding(src_embed)
        # src_embed.shape: [batch_size, src_len, dim_model]

        memory = self.transformer.encoder(
            src=src_embed,
            src_key_padding_mask=src_key_padding_mask
        )
        # memory.shape: [batch_size, src_len, dim_model]

        return memory

    def decode(self, memory, tgt, tgt_mask, memory_key_padding_mask):
        """根据 encoder memory 和已知目标端前缀解码英文序列。"""
        # memory.shape: [batch_size, src_len, dim_model]
        # tgt.shape: [batch_size, tgt_len]
        tgt_embed = self.en_embedding(tgt)
        tgt_embed = self.position_encoding(tgt_embed)
        # tgt_embed.shape: [batch_size, tgt_len, dim_model]

        output = self.transformer.decoder(
            tgt=tgt_embed,
            memory=memory,
            tgt_mask=tgt_mask,
            memory_key_padding_mask=memory_key_padding_mask
        )
        # output.shape: [batch_size, tgt_len, dim_model]

        output = self.linear(output)
        # output.shape: [batch_size, tgt_len, en_vocab_size]

        return output
