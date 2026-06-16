"""文本分词、词表管理与 token/id 转换模块。

机器翻译模型不能直接处理原始字符串，通常需要先完成：

原始句子 -> token 列表 -> token id 列表

本模块把“通用流程”和“具体语言规则”分开：
- `BaseTokenizer` 负责词表、token/id 映射、编码、解码等公共逻辑；
- `ChineseTokenizer` 负责中文字符级切分；
- `EnglishTokenizer` 负责英文 Treebank 规则切分。
"""

from pathlib import Path

from nltk import TreebankWordDetokenizer, TreebankWordTokenizer


class BaseTokenizer:
    """分词器基类。

    子类只需要实现 `tokenize()` 和 `detokenize()`，就可以复用词表构建、
    `encode()` 和 `decode()` 等公共逻辑。
    """

    # 特殊 token 固定放在词表最前面，方便 padding、未知词和序列边界处理。
    pad_token = '<pad>'
    unk_token = '<unk>'
    sos_token = '<sos>'
    eos_token = '<eos>'

    def __init__(self, vocab_list: list[str]):
        """根据词表列表初始化 tokenizer。

        Args:
            vocab_list: 词表 token 列表。列表下标会直接作为 token id。
        """
        self.vocab = vocab_list
        self.vocab_size = len(self.vocab)

        # token -> id，用于把文本编码成模型可以接收的整数序列。
        self.word2id = {word: id for id, word in enumerate(self.vocab)}

        # id -> token，用于把模型输出或调试用 id 序列还原成 token。
        self.id2word = {id: word for id, word in enumerate(self.vocab)}

        # 缓存常用特殊 token 的 id，训练时会频繁用于 padding、loss ignore 等位置。
        self.pad_token_id = self.word2id.get(self.pad_token)
        self.unk_token_id = self.word2id.get(self.unk_token)
        self.sos_token_id = self.word2id.get(self.sos_token)
        self.eos_token_id = self.word2id.get(self.eos_token)

    def __len__(self) -> int:
        """返回词表大小，让 `len(tokenizer)` 等价于 `tokenizer.vocab_size`。"""
        return self.vocab_size

    @classmethod
    def build_vocab(cls, sentences: list[str], vocab_file: Path):
        """从句子集合中构建词表文件。

        Args:
            sentences: 用于统计词表的原始句子列表。
            vocab_file: 词表输出文件路径，每行一个 token。
        """
        unique_tokens = set()
        for sentence in sentences:
            # 调用子类的 tokenize()，因此中文/英文可以复用同一套词表构建流程。
            tokens = cls.tokenize(sentence)
            unique_tokens.update(tokens)

        # 特殊 token 固定在前 4 位，后续普通 token 排序后写入，保证重复运行时 id 更稳定。
        all_tokens = [cls.pad_token, cls.unk_token, cls.sos_token, cls.eos_token] + sorted(unique_tokens)

        vocab_file.write_text('\n'.join(all_tokens), encoding='utf-8')

    @classmethod
    def from_vocab(cls, vocab_file: Path):
        """从词表文件加载 tokenizer 实例。

        `cls(vocab_list)` 表示：谁调用这个类方法，就创建谁的实例。
        例如 `ChineseTokenizer.from_vocab(...)` 会返回 `ChineseTokenizer` 实例。
        """
        text = vocab_file.read_text(encoding='utf-8')
        vocab_list = text.splitlines()
        return cls(vocab_list)

    @classmethod
    def tokenize(cls, sentence: str) -> list[str]:
        """把句子切分成 token 列表，必须由子类实现。"""
        raise NotImplementedError('子类必须实现 tokenize 方法')

    def detokenize(self, tokens: list[str]) -> str:
        """把 token 列表还原成字符串，必须由子类实现。"""
        raise NotImplementedError('子类必须实现 detokenize 方法')

    def encode(self, sentence: str, add_sos_eos: bool = False) -> list[int]:
        """把原始句子编码成 token id 列表。

        Args:
            sentence: 原始文本句子。
            add_sos_eos: 是否在序列首尾加入 `<sos>` 和 `<eos>`。
                目标端英文序列通常需要开启，方便构造 decoder input 和 label。

        Returns:
            token id 列表。词表中不存在的 token 会映射到 `<unk>` 的 id。
        """
        # 原始字符串 -> token 列表。
        tokens = self.tokenize(sentence)

        if add_sos_eos:
            tokens = [self.sos_token] + tokens + [self.eos_token]

        # token 列表 -> id 列表。dict.get() 的默认值用于兜底未登录词。
        return [self.word2id.get(token, self.unk_token_id) for token in tokens]

    def decode(self, token_ids: list[int]) -> str:
        """把 token id 列表解码回字符串。"""
        # id 列表 -> token 列表。
        tokens = [self.id2word[token_id] for token_id in token_ids]

        # token 列表 -> 具体语言的字符串。
        return self.detokenize(tokens)


class ChineseTokenizer(BaseTokenizer):
    """中文字符级分词器。

    当前实现把每个汉字、标点或字符都当作一个 token，简单直观，适合作为入门版本。
    """

    @classmethod
    def tokenize(cls, sentence: str) -> list[str]:
        """按字符切分中文句子。"""
        return list(sentence)

    def detokenize(self, tokens: list[str]) -> str:
        """把中文字符 token 直接拼接回句子。"""
        return ''.join(tokens)


class EnglishTokenizer(BaseTokenizer):
    """英文 Treebank 分词器。

    使用 NLTK 的 TreebankWordTokenizer/TreebankWordDetokenizer 处理英文标点、缩写等规则。
    """

    detokenizer = TreebankWordDetokenizer()
    tokenizer = TreebankWordTokenizer()

    @classmethod
    def tokenize(cls, sentence: str) -> list[str]:
        """按 Treebank 规则切分英文句子。"""
        return cls.tokenizer.tokenize(sentence)

    def detokenize(self, tokens: list[str]) -> str:
        """按 Treebank 规则把英文 token 列表还原成句子。"""
        return self.detokenizer.detokenize(tokens)


if __name__ == '__main__':
    sentences = [
        '我爱北京天安门',
        '我爱自然语言处理',
        '我爱北京'
    ]

    # 构建词表。
    ChineseTokenizer.build_vocab(sentences, Path('vocab.txt'))

    # 从词表创建分词器。
    zh_tokenizer = ChineseTokenizer.from_vocab(Path('vocab.txt'))

    # 示例中“上”“海”不在词表里，因此会被编码成 <unk> 的 id。
    ids = zh_tokenizer.encode('我爱上海')
    print(ids)
