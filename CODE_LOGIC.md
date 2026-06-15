# 代码逻辑详解

本文档说明当前英中翻译项目的代码结构、类、方法、关键变量，以及它们之间的调用关系。项目目前处于基础模块阶段：已经包含路径配置、语料读取/划分、中文字符级分词和词表编码能力。

## 1. 项目结构

```text
translation/
├── main.py              # 项目入口示例
├── src/
│   ├── __init__.py      # 标记 src 为 Python 包
│   ├── config.py        # 统一管理数据、模型、日志等目录路径
│   ├── process.py       # 读取英中平行语料并划分训练/测试集
│   └── tokenizer.py     # 分词器基类与中文字符级分词器
├── data/                # 数据目录，原始/处理后数据通常不提交 GitHub
├── models/              # 模型权重目录，通常不提交 GitHub
├── logs/                # 日志目录，通常不提交 GitHub
└── .gitignore           # 控制哪些文件不上传到 GitHub
```

## 2. 模块功能总览

| 文件 | 类型 | 主要功能 |
| --- | --- | --- |
| `main.py` | 入口脚本 | 提供一个最小运行入口，当前用于确认项目入口可执行。 |
| `src/config.py` | 配置模块 | 统一定义项目根目录、数据目录、模型目录、日志目录。 |
| `src/process.py` | 数据处理模块 | 读取 `data/raw/cmn.txt`，抽取英文和中文两列，并划分训练集/测试集。 |
| `src/tokenizer.py` | 分词模块 | 定义分词器基类 `BaseTokenizer` 和中文字符级分词器 `ChineseTokenizer`。 |
| `src/__init__.py` | 包标记文件 | 让 `src` 可以作为 Python 包被导入。 |

## 3. 类表

当前项目中主要类都在 `src/tokenizer.py`。

| 类名 | 父类 | 位置 | 作用 |
| --- | --- | --- | --- |
| `BaseTokenizer` | 无 | `src/tokenizer.py` | 分词器基类。负责词表管理、token/id 映射、编码、解码等通用逻辑。 |
| `ChineseTokenizer` | `BaseTokenizer` | `src/tokenizer.py` | 中文字符级分词器。实现中文句子的切分和还原规则。 |

### 类之间关系图

```mermaid
classDiagram
    class BaseTokenizer {
        +pad_token: str
        +unk_token: str
        +sos_token: str
        +eos_token: str
        +vocab: list[str]
        +word2id: dict[str, int]
        +id2word: dict[int, str]
        +build_vocab(sentences, vocab_file) void
        +from_vocab(vocab_file) BaseTokenizer
        +tokenize(sentence) list[str]
        +detokenize(tokens) str
        +encode(sentence) list[int]
        +decode(token_ids) str
    }

    class ChineseTokenizer {
        +tokenize(sentence) list[str]
        +detokenize(tokens) str
    }

    BaseTokenizer <|-- ChineseTokenizer
```

### 类职责说明

#### `BaseTokenizer`

`BaseTokenizer` 不关心具体语言如何分词，它只负责所有分词器都需要的通用能力：

1. 保存词表；
2. 建立 token 到 id 的映射；
3. 建立 id 到 token 的映射；
4. 根据句子集合生成词表文件；
5. 从词表文件加载分词器；
6. 把句子编码成 id 列表；
7. 把 id 列表解码成句子。

其中 `tokenize()` 和 `detokenize()` 是留给子类实现的接口。因为中文、英文、子词分词等规则不同，基类不能直接决定具体切分方式。

#### `ChineseTokenizer`

`ChineseTokenizer` 继承 `BaseTokenizer`，只补充中文相关的分词规则：

- `tokenize()`：把中文句子按字符切分；
- `detokenize()`：把字符列表直接拼回字符串。

例如：

```text
我爱北京 -> 我 / 爱 / 北 / 京
```

## 4. 方法表

| 方法/函数 | 所属文件 | 所属类 | 输入 | 输出 | 功能 |
| --- | --- | --- | --- | --- | --- |
| `print_hi(name)` | `main.py` | 无 | `name: str` | `None` | 打印项目启动提示。 |
| `process()` | `src/process.py` | 无 | 无 | `None` | 读取英中语料，删除缺失值，划分训练集和测试集。 |
| `BaseTokenizer.__init__(vocab_list)` | `src/tokenizer.py` | `BaseTokenizer` | `vocab_list: list[str]` | tokenizer 实例 | 初始化词表、`word2id`、`id2word` 和特殊 token id。 |
| `BaseTokenizer.build_vocab(sentences, vocab_file)` | `src/tokenizer.py` | `BaseTokenizer` 类方法 | `sentences: list[str]`，`vocab_file: Path` | `None` | 从句子列表中统计 token，加入特殊 token，并写入词表文件。 |
| `BaseTokenizer.from_vocab(vocab_file)` | `src/tokenizer.py` | `BaseTokenizer` 类方法 | `vocab_file: Path` | tokenizer 实例 | 从词表文件读取 token 列表，并创建分词器实例。 |
| `BaseTokenizer.tokenize(sentence)` | `src/tokenizer.py` | `BaseTokenizer` 类方法 | `sentence: str` | `list[str]` | 抽象接口。负责把句子切成 token，必须由子类实现。 |
| `BaseTokenizer.detokenize(tokens)` | `src/tokenizer.py` | `BaseTokenizer` | `tokens: list[str]` | `str` | 抽象接口。负责把 token 拼回句子，必须由子类实现。 |
| `BaseTokenizer.encode(sentence)` | `src/tokenizer.py` | `BaseTokenizer` | `sentence: str` | `list[int]` | 先分词，再把 token 转成 id；未知 token 映射为 `<unk>`。 |
| `BaseTokenizer.decode(token_ids)` | `src/tokenizer.py` | `BaseTokenizer` | `token_ids: list[int]` | `str` | 先把 id 转回 token，再调用 `detokenize()` 还原句子。 |
| `ChineseTokenizer.tokenize(sentence)` | `src/tokenizer.py` | `ChineseTokenizer` 类方法 | `sentence: str` | `list[str]` | 中文按字符切分。 |
| `ChineseTokenizer.detokenize(tokens)` | `src/tokenizer.py` | `ChineseTokenizer` | `tokens: list[str]` | `str` | 中文字符列表直接拼接成句子。 |

## 5. 关键变量表

### 5.1 `src/config.py` 关键变量

| 变量 | 类型 | 作用 |
| --- | --- | --- |
| `ROOT_DIR` | `Path` | 项目根目录，例如 `E:/ZephyrLLM/translation`。其他目录都基于它拼接。 |
| `DATA_DIR` | `Path` | 数据目录，指向 `ROOT_DIR / 'data'`。用于读取原始语料和保存处理后数据。 |
| `MODELS_DIR` | `Path` | 模型目录，指向 `ROOT_DIR / 'models'`。用于保存模型权重或检查点。 |
| `LOGS_DIR` | `Path` | 日志目录，指向 `ROOT_DIR / 'logs'`。用于保存训练、评估或调试日志。 |

### 5.2 `src/process.py` 关键变量

| 变量 | 类型 | 作用 |
| --- | --- | --- |
| `df` | `pandas.DataFrame` | 从 `cmn.txt` 读取出的完整英中平行语料，只保留 `en` 和 `zh` 两列。 |
| `train_df` | `pandas.DataFrame` | 训练集，占全部数据约 80%。后续用于训练翻译模型。 |
| `test_df` | `pandas.DataFrame` | 测试集，占全部数据约 20%。后续用于评估翻译模型效果。 |

### 5.3 `src/tokenizer.py` 类变量

| 变量 | 所属类 | 类型 | 作用 |
| --- | --- | --- | --- |
| `pad_token` | `BaseTokenizer` | `str` | 补齐符号。批量训练时把短句补到相同长度。 |
| `unk_token` | `BaseTokenizer` | `str` | 未知符号。输入 token 不在词表中时使用。 |
| `sos_token` | `BaseTokenizer` | `str` | 句子开始符号。常用于序列生成模型。 |
| `eos_token` | `BaseTokenizer` | `str` | 句子结束符号。常用于告诉模型生成结束。 |

### 5.4 `BaseTokenizer` 实例变量

| 变量 | 类型 | 作用 |
| --- | --- | --- |
| `self.vocab` | `list[str]` | 完整词表。列表下标就是 token id。 |
| `self.word2id` | `dict[str, int]` | token 到 id 的映射，用于编码。 |
| `self.id2word` | `dict[int, str]` | id 到 token 的映射，用于解码。 |
| `self.pad_token_id` | `int` | `<pad>` 对应的 id。 |
| `self.unk_token_id` | `int` | `<unk>` 对应的 id。 |
| `self.sos_token_id` | `int` | `<sos>` 对应的 id。 |
| `self.eos_token_id` | `int` | `<eos>` 对应的 id。 |

### 5.5 `src/tokenizer.py` 演示代码关键变量

| 变量 | 类型 | 作用 |
| --- | --- | --- |
| `sentences` | `list[str]` | 示例中文句子，用于演示如何构建词表。 |
| `zh_tokenizer` | `ChineseTokenizer` | 从 `vocab.txt` 加载出的中文分词器实例。 |
| `ids` | `list[int]` | `'我爱上海'` 编码后的 token id 列表。由于“上”“海”不在示例词表中，会映射到 `<unk>`。 |

## 6. 数据处理流程图

```mermaid
flowchart TD
    A[开始: 调用 process] --> B[读取 DATA_DIR/raw/cmn.txt]
    B --> C[pd.read_csv]
    C --> D[只取第 0 列英文和第 1 列中文]
    D --> E[命名列: en / zh]
    E --> F[dropna 删除缺失样本]
    F --> G[train_test_split]
    G --> H[train_df: 训练集 80%]
    G --> I[test_df: 测试集 20%]
    H --> J[当前暂存在内存中]
    I --> J
```

### 对应代码位置

```python
df = pd.read_csv(
    DATA_DIR / 'raw' / 'cmn.txt',
    sep='\t',
    header=None,
    usecols=[0, 1],
    names=['en', 'zh'],
).dropna()

train_df, test_df = train_test_split(df, test_size=0.2)
```

## 7. 分词编码流程图

```mermaid
flowchart LR
    A[原始句子: 我爱上海] --> B[ChineseTokenizer.tokenize]
    B --> C[tokens: 我 / 爱 / 上 / 海]
    C --> D[BaseTokenizer.encode]
    D --> E[查询 word2id]
    E --> F[ids: 例如 8 / 6 / 1 / 1]
    F --> G[模型可处理的数字序列]
```

这里的 `1` 通常代表 `<unk>`，表示该字符没有出现在词表中。

## 8. 解码流程图

```mermaid
flowchart LR
    A[token id 列表] --> B[BaseTokenizer.decode]
    B --> C[查询 id2word]
    C --> D[token 列表]
    D --> E[ChineseTokenizer.detokenize]
    E --> F[还原后的中文字符串]
```

编码和解码是一组相反方向的操作：

| 方向 | 流程 |
| --- | --- |
| 编码 | 原始句子 -> token 列表 -> id 列表 |
| 解码 | id 列表 -> token 列表 -> 原始句子 |

## 9. 方法调用关系图

### 9.1 构建词表时的方法关系

```mermaid
sequenceDiagram
    participant User as 调用者
    participant CT as ChineseTokenizer
    participant BT as BaseTokenizer
    participant File as vocab.txt

    User->>CT: build_vocab(sentences, vocab_file)
    loop 遍历每个 sentence
        CT->>CT: tokenize(sentence)
        CT-->>BT: 返回 tokens
        BT->>BT: unique_tokens.update(tokens)
    end
    BT->>BT: 加入 <pad>/<unk>/<sos>/<eos>
    BT->>File: write_text 写入词表
```

说明：

- 虽然调用的是 `ChineseTokenizer.build_vocab()`，但方法主体定义在 `BaseTokenizer` 中；
- 因为 `build_vocab()` 是类方法，所以里面的 `cls.tokenize(sentence)` 会调用子类 `ChineseTokenizer.tokenize()`；
- 这就是“基类提供流程，子类提供具体规则”的设计。

### 9.2 加载词表时的方法关系

```mermaid
sequenceDiagram
    participant User as 调用者
    participant CT as ChineseTokenizer
    participant File as vocab.txt
    participant Obj as ChineseTokenizer 实例

    User->>CT: from_vocab(vocab_file)
    CT->>File: read_text 读取词表文本
    CT->>CT: text.split('\n') 得到 vocab_list
    CT->>Obj: cls(vocab_list)
    Obj->>Obj: __init__ 初始化映射关系
    Obj-->>User: 返回分词器实例
```

### 9.3 编码时的方法关系

```mermaid
sequenceDiagram
    participant User as 调用者
    participant Obj as zh_tokenizer
    participant CT as ChineseTokenizer
    participant Map as word2id

    User->>Obj: encode('我爱上海')
    Obj->>CT: tokenize('我爱上海')
    CT-->>Obj: ['我', '爱', '上', '海']
    loop 遍历每个 token
        Obj->>Map: word2id.get(token, unk_token_id)
        Map-->>Obj: token id
    end
    Obj-->>User: [8, 6, 1, 1]
```

### 9.4 解码时的方法关系

```mermaid
sequenceDiagram
    participant User as 调用者
    participant Obj as zh_tokenizer
    participant Map as id2word
    participant CT as ChineseTokenizer

    User->>Obj: decode(token_ids)
    loop 遍历每个 token_id
        Obj->>Map: id2word[token_id]
        Map-->>Obj: token
    end
    Obj->>CT: detokenize(tokens)
    CT-->>Obj: 拼接后的字符串
    Obj-->>User: 返回句子
```

## 10. 运行入口关系图

```mermaid
flowchart TD
    A[python main.py] --> B[执行 print_hi]
    C[python -m src.process] --> D[执行 process]
    E[python -m src.tokenizer] --> F[构建 vocab.txt]
    F --> G[加载 ChineseTokenizer]
    G --> H[编码 我爱上海]
    H --> I[打印 id 列表]
```

三个入口当前职责不同：

| 命令 | 作用 |
| --- | --- |
| `python main.py` | 运行项目入口示例。 |
| `python -m src.process` | 读取并划分英中语料。 |
| `python -m src.tokenizer` | 演示中文词表构建、加载和编码。 |

## 11. `.gitignore` 的作用说明

`.gitignore` 的核心目标是：**让 GitHub 只展示代码和必要文档，不展示本地环境、数据、模型产物或助手工具痕迹。**

当前主要忽略内容包括：

| 类别 | 示例 | 原因 |
| --- | --- | --- |
| 本地隐藏文件 | `.*`，但保留 `.gitignore` | 避免上传本地工具、配置或助手记录。 |
| IDE 配置 | `.idea/`、`.vscode/` | 这些是个人开发环境配置，不属于项目代码。 |
| Python 缓存 | `__pycache__/`、`*.pyc` | 自动生成文件，不需要提交。 |
| 虚拟环境 | `.venv/`、`venv/` | 体积大，而且不同机器环境不同。 |
| 数据文件 | `data/raw/`、`data/processed/` | 数据集通常较大，也可能有版权/隐私问题。 |
| 模型产物 | `models/`、`*.pt`、`*.ckpt` | 模型权重通常很大，不适合直接放 GitHub。 |
| 日志产物 | `logs/`、`runs/` | 运行过程产生的临时记录，不属于源码。 |
| 生成词表 | `vocab.txt`、`src/vocab.txt` | 可由代码重新生成，属于派生产物。 |
