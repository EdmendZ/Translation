"""模型评估脚本。

本模块负责在测试集上评估训练好的 `models/best_model.pt`。

评估流程：
1. 加载 tokenizer 和模型权重；
2. 读取测试集 DataLoader；
3. 复用 `predict_batch()` 对每个 batch 做贪心解码；
4. 从测试集 label 中取出参考答案；
5. 使用 NLTK 的 `corpus_bleu()` 计算语料级 BLEU 分数。
"""

import torch
from nltk.translate.bleu_score import corpus_bleu
from tqdm import tqdm

from src.config import MODELS_DIR
from src.dataset import get_dataloader
from src.model import TranslationModel
from src.predict import predict_batch
from src.tokenizer import ChineseTokenizer, EnglishTokenizer


def evaluate(dataloader, model, zh_tokenizer, en_tokenizer, device) -> float:
    """在给定数据集上计算 BLEU 分数。

    Args:
        dataloader: 通常是测试集 DataLoader，返回 encoder_inputs、decoder_inputs、labels。
        model: 已加载参数的 `TranslationModel`。
        zh_tokenizer: 中文 tokenizer，用于推理阶段构造中文 padding mask。
        en_tokenizer: 英文 tokenizer，用于识别参考答案中的 `<eos>`。
        device: 评估设备，通常是 cuda 或 cpu。

    Returns:
        语料级 BLEU 分数。分数越高，表示预测结果和参考翻译越接近。
    """
    # corpus_bleu 的输入格式：
    # all_predictions: [[pred_token, pred_token, ...], ...]
    # all_references:  [[[ref_token, ref_token, ...]], ...]
    # 每个预测句子可以对应多个参考翻译，所以 reference 外面需要再套一层列表。
    all_predictions = []
    all_references = []

    for encoder_inputs, decoder_inputs, labels in tqdm(dataloader, desc='Evaluate'):
        # 复用推理模块的 batch 解码逻辑，保证评估和实际预测使用同一套生成策略。
        batch_result = predict_batch(encoder_inputs, model, zh_tokenizer, en_tokenizer, device)
        all_predictions.extend(batch_result)

        # labels 来源于 dataset.py 中的 en[1:]，通常形如：
        # [I, love, you, <eos>, <pad>, <pad>, ...]
        # BLEU 只需要真实参考 token，因此截取到 <eos> 之前，并包装成单参考格式。
        all_references.extend(
            [[token_ids[:token_ids.index(en_tokenizer.eos_token_id)]] for token_ids in labels.tolist()]
        )

    return corpus_bleu(all_references, all_predictions)


if __name__ == '__main__':
    # 设备。
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 分词器。
    zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / 'zh_vocab.txt')
    en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / 'en_vocab.txt')

    # 模型。
    model = TranslationModel(zh_vocab_size=zh_tokenizer.vocab_size, zh_pad_index=zh_tokenizer.pad_token_id,
                             en_vocab_size=en_tokenizer.vocab_size, en_pad_index=en_tokenizer.pad_token_id)
    model.load_state_dict(torch.load(MODELS_DIR / 'best_model.pt'))

    # 测试集数据。
    dataloader = get_dataloader(train=False)

    print(evaluate(dataloader, model, zh_tokenizer, en_tokenizer, device))
