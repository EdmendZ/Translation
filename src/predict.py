"""模型推理脚本。

本模块负责把训练好的 `models/best_model.pt` 用于中译英生成。

推理阶段和训练阶段最大的区别是：
- 训练时已经有完整英文目标句，可以一次性构造 `decoder_input` 和 `label`；
- 推理时没有目标句，只能从 `<sos>` 开始，每次预测一个 token，再把预测结果拼回 decoder 输入。

当前实现使用贪心解码：每一步都选择 logits 最大的 token，直到所有样本都生成 `<eos>`，
或者达到 `MAX_STEPS` 上限。
"""

import torch
from torch.nn.utils.rnn import pad_sequence

from src.config import MODELS_DIR, MAX_STEPS
from src.model import TranslationModel
from src.tokenizer import ChineseTokenizer, EnglishTokenizer


def predict_batch(encoder_inputs, model, zh_tokenizer, en_tokenizer, device) -> list[list[int]]:
    """对一个中文 id batch 执行贪心解码。

    Args:
        encoder_inputs: padding 后的中文源端 token id，形状 `[batch_size, src_len]`。
        model: 已加载参数的 `TranslationModel`。
        zh_tokenizer: 中文 tokenizer，用于取得中文 `<pad>` id。
        en_tokenizer: 英文 tokenizer，用于取得 `<sos>`、`<eos>` 等目标端特殊 token id。
        device: 推理设备，通常是 cuda 或 cpu。

    Returns:
        每条样本预测出的英文 token id 序列。返回结果已经去掉开头的 `<sos>`，并在有 `<eos>` 时截断到 `<eos>` 之前。
    """
    # encoder_inputs.shape: [batch_size, src_len]
    encoder_inputs = encoder_inputs.to(device)

    model.to(device)
    model.eval()

    with torch.no_grad():
        # 先编码整句中文，得到 decoder 后续 cross-attention 会使用的 memory。
        src_key_padding_mask = (encoder_inputs == zh_tokenizer.pad_token_id)
        memory = model.encode(src=encoder_inputs, src_key_padding_mask=src_key_padding_mask)
        # memory.shape: [batch_size, src_len, dim_model]

        # decoder 输入从目标端句子开始符 <sos> 起步。
        batch_size = encoder_inputs.shape[0]
        decoder_inputs = torch.full(size=[batch_size, 1], fill_value=en_tokenizer.sos_token_id, device=device)

        # 标记每条样本是否已经生成 <eos>。全部完成后可以提前结束循环。
        is_finish = torch.full(size=[batch_size], fill_value=False, device=device)

        for step in range(MAX_STEPS):
            # decoder 自注意力仍然需要因果 mask，保证当前位置只能看见已生成的前缀。
            tgt_mask = model.transformer.generate_square_subsequent_mask(sz=decoder_inputs.shape[-1], device=device)

            logits = model.decode(
                memory=memory,
                tgt=decoder_inputs,
                tgt_mask=tgt_mask,
                memory_key_padding_mask=src_key_padding_mask
            )

            # logits.shape: [batch_size, tgt_len, en_vocab_size]
            # 只取最后一个位置，因为它对应“基于当前完整前缀预测下一个 token”。
            next_token_logits = logits[:, -1, :]
            # next_token_logits.shape: [batch_size, en_vocab_size]

            # 贪心解码：直接选当前分布中分数最高的 token。
            next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
            # next_token_ids.shape: [batch_size, 1]

            # 把新生成的 token 追加到 decoder 输入，供下一步继续生成。
            decoder_inputs = torch.cat([decoder_inputs, next_token_ids], dim=-1)
            # decoder_inputs.shape: [batch_size, tgt_len]

            # 更新完成标识：只要某条样本生成过 <eos>，后续就视为完成。
            is_finish |= next_token_ids.squeeze(-1) == en_tokenizer.eos_token_id

            if is_finish.all():
                break

        # 取出预测结果：去掉开头的 <sos>，如果生成了 <eos>，也去掉 <eos> 及其后面的内容。
        token_ids_list = decoder_inputs.tolist()
        batch_result = []
        for token_ids in token_ids_list:
            if en_tokenizer.eos_token_id in token_ids:
                batch_result.append(token_ids[1:token_ids.index(en_tokenizer.eos_token_id)])
            else:
                batch_result.append(token_ids[1:])
        return batch_result


def predict(text: str | list[str], model, zh_tokenizer, en_tokenizer, device) -> str | list[str]:
    """翻译单条中文句子或一批中文句子。

    Args:
        text: 中文字符串，或中文字符串列表。
        model: 已加载参数的 `TranslationModel`。
        zh_tokenizer: 中文 tokenizer，用于把中文文本编码成 id。
        en_tokenizer: 英文 tokenizer，用于把预测出的英文 id 解码成字符串。
        device: 推理设备，通常是 cuda 或 cpu。

    Returns:
        如果输入是单个字符串，返回单个英文字符串；如果输入是列表，返回英文字符串列表。
    """
    # 统一转成列表处理，最后再按原输入类型还原返回值。
    is_str = isinstance(text, str)
    if is_str:
        text = [text]

    # 中文原始文本 -> 中文 token id，并 padding 成 batch 张量。
    indexes_list = [torch.tensor(zh_tokenizer.encode(sentence), dtype=torch.long) for sentence in text]
    encoder_inputs = pad_sequence(indexes_list, batch_first=True, padding_value=en_tokenizer.pad_token_id)
    # encoder_inputs.shape: [batch_size, seq_len]

    # 执行 batch 推理，得到英文 token id。
    batch_result = predict_batch(encoder_inputs, model, zh_tokenizer, en_tokenizer, device)

    # 英文 token id -> 英文字符串。
    result = [en_tokenizer.decode(result) for result in batch_result]

    if is_str:
        return result[0]
    return result


if __name__ == '__main__':
    # 简单手动测试：加载已训练好的最佳模型，并翻译两条中文句子。
    text = ['我喜欢你。', '我喜欢打篮球。']

    # 设备。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 分词器。
    zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / 'en_vocab.txt')

    # 模型。
    model = TranslationModel(zh_vocab_size=zh_tokenizer.vocab_size, zh_pad_index=zh_tokenizer.pad_token_id,
                             en_vocab_size=en_tokenizer.vocab_size, en_pad_index=en_tokenizer.pad_token_id)
    model.load_state_dict(torch.load(MODELS_DIR / 'best_model.pt'))

    print(predict(text, model, zh_tokenizer, en_tokenizer, device))
