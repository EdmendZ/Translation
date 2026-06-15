"""文本分词与词表管理模块。

在机器翻译任务中，神经网络通常不能直接处理原始字符串，而是需要先把句子转换成数字 id：

句子 -> token 列表 -> token id 列表

本模块提供一个通用的 `BaseTokenizer`，负责词表构建、token/id 映射、编码和解码；
具体语言如何切分 token，则交给子类实现。当前已经实现了一个中文字符级分词器 `ChineseTokenizer`。
"""

from pathlib import Path


class BaseTokenizer:
    """分词器基类。

    基类只处理“通用流程”：维护词表、把 token 转成 id、把 id 转回 token。
    不同语言的分词规则差异很大，所以 `tokenize` 和 `detokenize` 留给子类实现。
    """

    # padding token：用于把同一批次中的短句补齐到相同长度。
    pad_token = '<pad>'

    # unknown token：当输入中出现词表没有收录的 token 时，用它兜底表示未知词。
    unk_token = '<unk>'

    # start-of-sentence token：可用于标记一句话的开始，常见于序列到序列模型。
    sos_token = '<sos>'

    # end-of-sentence token：可用于标记一句话的结束，帮助模型判断何时停止生成。
    eos_token = '<eos>'

    def __init__(self, vocab_list: list[str]) -> None:
        """根据词表列表初始化 token/id 双向映射。

        Args:
            vocab_list: 按行读取到的词表。列表下标会直接作为 token id。
        """

        self.vocab = vocab_list

        # word2id 用于编码：token -> 数字 id。
        self.word2id = {word: id for id, word in enumerate(self.vocab)}

        # id2word 用于解码：数字 id -> token。
        self.id2word = {id: word for id, word in enumerate(self.vocab)}

        # 提前保存特殊 token 的 id，后续构造模型输入、padding 或处理未知词时会频繁使用。
        self.pad_token_id = self.word2id[self.pad_token]
        self.unk_token_id = self.word2id[self.unk_token]
        self.sos_token_id = self.word2id[self.sos_token]
        self.eos_token_id = self.word2id[self.eos_token]

    @classmethod
    def build_vocab(cls, sentences: list[str], vocab_file: Path) -> None:
        """从一组句子中统计唯一 token，并写入词表文件。

        Args:
            sentences: 用于构建词表的句子列表。
            vocab_file: 词表输出路径，每行保存一个 token。
        """

        unique_tokens = set()

        # 逐句调用子类的 tokenize 方法。这样同一套构建词表流程可以复用于中文、英文等不同语言。
        for sentence in sentences:
            tokens = cls.tokenize(sentence)
            unique_tokens.update(tokens)

        # 特殊 token 放在词表最前面，确保它们的 id 稳定且容易记忆。
        all_tokens = [cls.pad_token, cls.unk_token, cls.sos_token, cls.eos_token] + list(unique_tokens)

        # 使用 UTF-8 保存，避免中文 token 写入文件时出现编码问题。
        vocab_file.write_text('\n'.join(all_tokens), encoding='utf-8')

    @classmethod
    def from_vocab(cls, vocab_file: Path) -> 'BaseTokenizer':
        """从已有词表文件加载分词器。

        Args:
            vocab_file: 由 build_vocab 生成的词表文件路径。

        Returns:
            使用该词表初始化后的分词器实例。
        """

        text = vocab_file.read_text(encoding='utf-8')
        vocab_list = text.split('\n')
        return cls(vocab_list)

    @classmethod
    def tokenize(cls, sentence: str) -> list[str]:
        """把句子切分成 token 列表。

        子类必须重写这个方法。例如中文可以按字切分，英文可以按空格或更复杂的规则切分。
        """

        raise NotImplementedError('子类必须实现 tokenize 方法')

    def detokenize(self, tokens: list[str]) -> str:
        """把 token 列表还原成字符串。

        子类必须重写这个方法，并与 tokenize 的规则保持对应关系。
        """

        raise NotImplementedError('子类必须实现 detokenize 方法')

    def encode(self, sentence: str) -> list[int]:
        """把原始句子编码成 token id 列表。

        Args:
            sentence: 原始文本句子。

        Returns:
            每个 token 对应的整数 id；词表中不存在的 token 会映射到 unk_token_id。
        """

        # 第一步：原始字符串 -> token 列表。
        tokens = self.tokenize(sentence)

        # 第二步：token 列表 -> id 列表。get 的第二个参数用于处理未登录词。
        return [self.word2id.get(token, self.unk_token_id) for token in tokens]

    def decode(self, token_ids: list[int]) -> str:
        """把 token id 列表解码回字符串。

        Args:
            token_ids: 模型输入或输出中的整数 id 列表。

        Returns:
            根据词表还原出的文本。
        """

        # 第一步：id 列表 -> token 列表。
        tokens = [self.id2word[token_id] for token_id in token_ids]

        # 第二步：token 列表 -> 原始风格字符串。
        return self.detokenize(tokens)


class ChineseTokenizer(BaseTokenizer):
    """中文字符级分词器。

    当前实现把每个汉字、标点或字符都当作一个 token。
    这种方式简单直观，适合作为入门版本；后续也可以替换成 jieba、SentencePiece 等更复杂的分词方式。
    """

    @classmethod
    def tokenize(cls, sentence: str) -> list[str]:
        """按字符切分中文句子。"""

        return list(sentence)

    def detokenize(self, tokens: list[str]) -> str:
        """把字符 token 直接拼接回句子。"""

        return ''.join(tokens)


if __name__ == '__main__':
    # 构造三句示例中文语料，用来演示词表构建流程。
    sentences = [
        '我爱北京天安门',
        '我爱自然语言处理',
        '我爱北京',
    ]

    # 根据示例语料生成词表文件。词表中会先写入 4 个特殊 token，再写入语料中出现过的字符。
    ChineseTokenizer.build_vocab(sentences, Path('vocab.txt'))

    # 从刚刚生成的词表文件加载中文分词器。
    zh_tokenizer = ChineseTokenizer.from_vocab(Path('vocab.txt'))

    # “上海”没有出现在示例语料中，所以“上”“海”会被编码成 <unk> 对应的 id。
    ids = zh_tokenizer.encode('我爱上海')
    print(ids)
