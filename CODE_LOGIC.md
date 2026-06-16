# 代码逻辑说明

本文档说明当前项目的**核心代码关系**：路径配置、数据预处理、分词器、数据集、Transformer 模型和训练入口。

当前项目目标是构建一个入门版中译英 Transformer 训练链路：

```text
原始英中平行语料 -> 构建词表 -> 编码成 token id -> DataLoader -> Transformer 模型初始化/训练
```

---

## 1. 当前核心模块总览

```mermaid
flowchart TD
    A[src/config.py<br/>路径/训练/模型配置] --> B[src/process.py<br/>数据预处理]
    A --> C[src/dataset.py<br/>Dataset/DataLoader]
    A --> D[src/model.py<br/>Transformer 模型]
    A --> E[src/train.py<br/>训练入口]

    F[src/tokenizer.py<br/>分词/词表/token id] --> B
    F --> E

    B --> G[models/zh_vocab.txt]
    B --> H[models/en_vocab.txt]
    B --> I[data/processed/train.jsonl]
    B --> J[data/processed/test.jsonl]

    I --> C
    J --> C
    C --> K[encoder_inputs]
    C --> L[decoder_inputs]
    C --> M[labels]

    G --> E
    H --> E
    E --> D
    K --> D
    L --> D
    D --> N[logits<br/>batch_size × tgt_len × en_vocab_size]
```

| 模块 | 核心作用 | 关键输出/对象 |
| --- | --- | --- |
| `src/config.py` | 集中管理路径、训练参数、模型参数 | `DATA_DIR`、`MODELS_DIR`、`BATCH_SIZE`、`DIM_MODEL` 等 |
| `src/tokenizer.py` | 构建词表，完成文本、token、id 之间的转换 | `ChineseTokenizer`、`EnglishTokenizer`、`vocab_size` |
| `src/process.py` | 读取原始语料，划分数据集，构建词表，保存 id 数据 | `zh_vocab.txt`、`en_vocab.txt`、`train.jsonl`、`test.jsonl` |
| `src/dataset.py` | 读取 id 数据，构造 encoder/decoder 输入和 label | `encoder_inputs`、`decoder_inputs`、`labels` |
| `src/model.py` | 定义 Transformer 中译英模型 | `TranslationModel` |
| `src/train.py` | 加载词表、创建模型、创建 DataLoader、初始化 loss 和 optimizer | `model`、`dataloader`、`loss_fn`、`optimizer` |

---

## 2. 配置模块：`src/config.py`

`config.py` 把项目中会被多个模块复用的路径和超参数集中放在一起。

### 2.1 路径参数

| 变量 | 当前值/来源 | 作用 |
| --- | --- | --- |
| `ROOT_DIR` | `Path(__file__).resolve().parents[1]` | 项目根目录。 |
| `DATA_DIR` | `ROOT_DIR / 'data'` | 数据目录，包含 `raw/` 和 `processed/`。 |
| `MODELS_DIR` | `ROOT_DIR / 'models'` | 当前用于保存词表，后续也可保存模型 checkpoint。 |
| `LOGS_DIR` | `ROOT_DIR / 'logs'` | 日志输出目录。 |

### 2.2 训练参数

| 变量 | 当前值 | 作用 |
| --- | --- | --- |
| `BATCH_SIZE` | `64` | `DataLoader` 每个 batch 的样本数。 |
| `LEARNING_RATE` | `1e-3` | Adam 优化器学习率。 |

### 2.3 模型参数

| 变量 | 当前值 | 作用 |
| --- | --- | --- |
| `DIM_MODEL` | `256` | embedding、位置编码、Transformer 隐藏状态维度。 |
| `NUM_HEAD` | `4` | 多头注意力 head 数，要求 `DIM_MODEL` 能被它整除。 |
| `NUM_ENCODER_LAYERS` | `2` | Transformer encoder 层数。 |
| `NUM_DECODER_LAYERS` | `2` | Transformer decoder 层数。 |
| `DIM_FEEDFORWARD` | `4 * DIM_MODEL` | Transformer 前馈网络隐藏层维度。 |

---

## 3. 分词器模块：`src/tokenizer.py`

### 3.1 类关系

```mermaid
classDiagram
    class BaseTokenizer {
        +pad_token
        +unk_token
        +sos_token
        +eos_token
        +vocab
        +vocab_size
        +word2id
        +id2word
        +pad_token_id
        +unk_token_id
        +sos_token_id
        +eos_token_id
        +__len__()
        +build_vocab()
        +from_vocab()
        +tokenize()
        +detokenize()
        +encode()
        +decode()
    }

    class ChineseTokenizer {
        +tokenize()
        +detokenize()
    }

    class EnglishTokenizer {
        +tokenizer
        +detokenizer
        +tokenize()
        +detokenize()
    }

    BaseTokenizer <|-- ChineseTokenizer
    BaseTokenizer <|-- EnglishTokenizer
```

### 3.2 `BaseTokenizer` 的职责

`BaseTokenizer` 负责所有语言都通用的部分：

1. 保存词表：`self.vocab`；
2. 保存词表大小：`self.vocab_size`；
3. 建立 token 到 id 的映射：`self.word2id`；
4. 建立 id 到 token 的映射：`self.id2word`；
5. 保存特殊 token 的 id；
6. 提供 `build_vocab()` / `from_vocab()` / `encode()` / `decode()`。

核心初始化逻辑：

```python
self.vocab = vocab_list
self.vocab_size = len(self.vocab)
self.word2id = {word: id for id, word in enumerate(self.vocab)}
self.id2word = {id: word for id, word in enumerate(self.vocab)}

self.pad_token_id = self.word2id.get(self.pad_token)
self.unk_token_id = self.word2id.get(self.unk_token)
self.sos_token_id = self.word2id.get(self.sos_token)
self.eos_token_id = self.word2id.get(self.eos_token)
```

| 属性 | 作用 |
| --- | --- |
| `vocab` | 完整 token 列表，下标就是 token id。 |
| `vocab_size` | 词表大小，用于创建 `nn.Embedding` 和输出层。 |
| `word2id` | 编码时使用：`token -> id`。 |
| `id2word` | 解码时使用：`id -> token`。 |
| `pad_token_id` | padding token 的 id。当前 `<pad>` 固定在词表第 0 位。 |
| `unk_token_id` | 未登录 token 的兜底 id。 |
| `sos_token_id` | 句子开始 token 的 id。 |
| `eos_token_id` | 句子结束 token 的 id。 |

### 3.3 为什么有 `__len__()`

当前 `BaseTokenizer` 实现了：

```python
def __len__(self) -> int:
    return self.vocab_size
```

因此下面两种写法等价：

```python
len(zh_tokenizer)
zh_tokenizer.vocab_size
```

这可以解决训练阶段常见的词表大小读取问题，例如创建模型时需要：

```python
zh_vocab_size = zh_tokenizer.vocab_size
en_vocab_size = en_tokenizer.vocab_size
```

### 3.4 词表构建：`build_vocab()`

```mermaid
sequenceDiagram
    participant P as process.py
    participant T as Tokenizer 类
    participant F as vocab.txt

    P->>T: build_vocab(sentences, vocab_file)
    loop 每个句子
        T->>T: tokenize(sentence)
        T->>T: unique_tokens.update(tokens)
    end
    T->>T: 加入 <pad>/<unk>/<sos>/<eos>
    T->>T: sorted(unique_tokens)
    T->>F: 写入词表文件
```

当前词表顺序：

```python
[pad, unk, sos, eos] + sorted(unique_tokens)
```

这样做有两个好处：

1. 特殊 token id 稳定：
   - `<pad>` 通常是 `0`；
   - `<unk>` 通常是 `1`；
   - `<sos>` 通常是 `2`；
   - `<eos>` 通常是 `3`。
2. 普通 token 排序后写入，避免 `set` 随机顺序导致每次运行词表 id 大幅变化。

### 3.5 从词表加载：`from_vocab()`

```python
text = vocab_file.read_text(encoding='utf-8')
vocab_list = text.splitlines()
return cls(vocab_list)
```

`return cls(vocab_list)` 的意思是：

> 谁调用 `from_vocab()`，就创建谁的实例。

例如：

```python
ChineseTokenizer.from_vocab(MODELS_DIR / 'zh_vocab.txt')
```

等价于：

```python
ChineseTokenizer(vocab_list)
```

而：

```python
EnglishTokenizer.from_vocab(MODELS_DIR / 'en_vocab.txt')
```

等价于：

```python
EnglishTokenizer(vocab_list)
```

### 3.6 编码与解码

编码流程：

```mermaid
sequenceDiagram
    participant U as 调用者
    participant T as tokenizer
    participant M as word2id

    U->>T: encode(sentence, add_sos_eos=True/False)
    T->>T: tokenize(sentence)
    T->>T: 可选添加 <sos>/<eos>
    T->>M: 查询每个 token 的 id
    M-->>T: id 列表
    T-->>U: list[int]
```

中文例子：

```python
zh_tokenizer.encode('我爱北京', add_sos_eos=False)
# [中文 token id...]
```

英文例子：

```python
en_tokenizer.encode('I love Beijing.', add_sos_eos=True)
# [<sos> id, I id, love id, Beijing id, . id, <eos> id]
```

`process.py` 当前就是这样使用的：

- 中文 `zh`：`add_sos_eos=False`；
- 英文 `en`：`add_sos_eos=True`。

---

## 4. 数据预处理模块：`src/process.py`

`process.py` 的目标是把原始文本语料转换成训练能直接读取的整数 id 数据。

### 4.1 输入与输出

输入：

```text
data/raw/cmn.txt
```

输出：

| 文件 | 内容 |
| --- | --- |
| `models/zh_vocab.txt` | 中文词表，每行一个 token。 |
| `models/en_vocab.txt` | 英文词表，每行一个 token。 |
| `data/processed/train.jsonl` | 训练集，每行一个样本，`zh`/`en` 都是整数 id 列表。 |
| `data/processed/test.jsonl` | 测试集，每行一个样本，`zh`/`en` 都是整数 id 列表。 |

### 4.2 处理流程

```mermaid
flowchart TD
    A[data/raw/cmn.txt] --> B[pd.read_csv]
    B --> C[保留 en/zh 两列]
    C --> D[dropna]
    D --> E[train_test_split]
    E --> F[train_df]
    E --> G[test_df]

    F --> H[ChineseTokenizer.build_vocab]
    F --> I[EnglishTokenizer.build_vocab]
    H --> J[models/zh_vocab.txt]
    I --> K[models/en_vocab.txt]

    J --> L[ChineseTokenizer.from_vocab]
    K --> M[EnglishTokenizer.from_vocab]

    L --> N[zh encode<br/>add_sos_eos=False]
    M --> O[en encode<br/>add_sos_eos=True]

    F --> N
    G --> N
    F --> O
    G --> O

    N --> P[data/processed/train.jsonl/test.jsonl]
    O --> P
```

### 4.3 核心代码含义

读取语料：

```python
df = pd.read_csv(
    DATA_DIR / 'raw' / 'cmn.txt',
    sep='\t',
    header=None,
    usecols=[0, 1],
    names=['en', 'zh'],
    encoding='utf-8'
).dropna()
```

划分训练集/测试集：

```python
train_df, test_df = train_test_split(df, test_size=0.2)
```

只用训练集构建词表：

```python
ChineseTokenizer.build_vocab(train_df['zh'].tolist(), MODELS_DIR / 'zh_vocab.txt')
EnglishTokenizer.build_vocab(train_df['en'].tolist(), MODELS_DIR / 'en_vocab.txt')
```

原因：测试集只用于评估，不应该提前参与词表统计。

编码数据：

```python
train_df['zh'] = train_df['zh'].apply(lambda x: zh_tokenizer.encode(x, add_sos_eos=False))
train_df['en'] = train_df['en'].apply(lambda x: en_tokenizer.encode(x, add_sos_eos=True))
```

英文目标端加入 `<sos>/<eos>` 是为了后续在 `dataset.py` 里构造：

```text
decoder_input = en[:-1]
label         = en[1:]
```

保存 JSON Lines：

```python
train_df.to_json(DATA_DIR / 'processed' / 'train.jsonl', orient='records', lines=True)
test_df.to_json(DATA_DIR / 'processed' / 'test.jsonl', orient='records', lines=True)
```

当前单行数据结构类似：

```json
{"en": [2, 50, 120, 300, 9, 3], "zh": [102, 88, 45, 73]}
```

---

## 5. 数据集模块：`src/dataset.py`

`dataset.py` 负责把 `train.jsonl` / `test.jsonl` 中的整数 id 数据转换成 PyTorch 训练所需张量。

### 5.1 `TranslationDataset`

```python
self.data = pd.read_json(data_file, orient='records', lines=True).to_dict(orient='records')
```

读取后，`self.data` 是一个列表：

```python
[
    {'en': [2, 50, 120, 300, 9, 3], 'zh': [102, 88, 45, 73]},
    ...
]
```

### 5.2 单条样本拆分

`__getitem__()` 返回三项：

```python
encoder_input = torch.tensor(line['zh'], dtype=torch.long)
decoder_input = torch.tensor(line['en'][:-1], dtype=torch.long)
label = torch.tensor(line['en'][1:], dtype=torch.long)
```

| 返回值 | 来源 | 作用 |
| --- | --- | --- |
| `encoder_input` | `line['zh']` | 中文源端输入，送入 Transformer encoder。 |
| `decoder_input` | `line['en'][:-1]` | 英文目标端去掉最后一个 token，送入 Transformer decoder。 |
| `label` | `line['en'][1:]` | 英文目标端去掉第一个 token，作为监督标签。 |

如果英文完整序列是：

```text
<sos> I love you <eos>
```

那么：

```text
decoder_input: <sos> I love you
label:          I love you <eos>
```

### 5.3 batch padding

`collate_fn()` 把不同长度的样本补齐成同一个张量：

```python
encoder_inputs_tensor = pad_sequence(encoder_inputs, batch_first=True, padding_value=0)
decoder_inputs_tensor = pad_sequence(decoder_inputs, batch_first=True, padding_value=0)
labels_tensor = pad_sequence(labels, batch_first=True, padding_value=0)
```

输出形状：

| 张量 | 形状 | 说明 |
| --- | --- | --- |
| `encoder_inputs_tensor` | `[batch_size, src_len]` | padding 后的中文源端 batch。 |
| `decoder_inputs_tensor` | `[batch_size, tgt_len]` | padding 后的英文 decoder 输入 batch。 |
| `labels_tensor` | `[batch_size, tgt_len]` | padding 后的英文监督标签 batch。 |

当前 label 的 padding 值是 `0`，也就是 `<pad>` 的 id。训练时 `CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_id)` 会忽略这些 padding 位置。

---

## 6. 模型模块：`src/model.py`

模型由两部分组成：

1. `PositionEncoding`：正弦/余弦位置编码；
2. `TranslationModel`：基于 `torch.nn.Transformer` 的 encoder-decoder 模型。

### 6.1 `PositionEncoding`

Transformer 自注意力本身不包含 token 顺序信息，所以需要给 embedding 加上位置编码。

```python
pe[pos, _2i] = math.sin(pos / (10000 ** (_2i / DIM_MODEL)))
pe[pos, _2i + 1] = math.cos(pos / (10000 ** (_2i / DIM_MODEL)))
```

`pe` 通过 `register_buffer()` 注册：

```python
self.register_buffer('pe', pe)
```

含义：

- 它会随着模型一起保存；
- 它会随着模型一起移动到 CPU/GPU；
- 但它不是可训练参数，不会被 optimizer 更新。

位置编码输入输出：

```text
输入 embed: [batch_size, seq_len, DIM_MODEL]
输出:       [batch_size, seq_len, DIM_MODEL]
```

### 6.2 `TranslationModel` 结构

```mermaid
flowchart TD
    A[src<br/>中文 token id] --> B[zh_embedding]
    B --> C[position_encoding]
    C --> D[Transformer encoder]
    D --> E[memory]

    F[tgt<br/>英文 decoder input id] --> G[en_embedding]
    G --> H[position_encoding]
    H --> I[Transformer decoder]
    E --> I
    I --> J[linear]
    J --> K[logits<br/>英文词表分布]
```

初始化参数：

```python
def __init__(self, zh_vocab_size, zh_pad_index, en_vocab_size, en_pad_index):
```

| 参数 | 作用 |
| --- | --- |
| `zh_vocab_size` | 中文 embedding 的词表大小。 |
| `zh_pad_index` | 中文 `<pad>` id，传给中文 embedding 的 `padding_idx`。 |
| `en_vocab_size` | 英文 embedding 的词表大小，也是最终输出层维度。 |
| `en_pad_index` | 英文 `<pad>` id，传给英文 embedding 的 `padding_idx`。 |

### 6.3 前向传播

`forward()`：

```python
memory = self.encode(src, src_key_padding_mask)
output = self.decode(memory, tgt, tgt_mask, src_key_padding_mask)
return output
```

输入输出约定：

| 名称 | 形状 | 说明 |
| --- | --- | --- |
| `src` | `[batch_size, src_len]` | 中文源端 token id。 |
| `src_key_padding_mask` | `[batch_size, src_len]` | 中文 padding mask，True 表示 padding。 |
| `tgt` | `[batch_size, tgt_len]` | 英文 decoder input token id。 |
| `tgt_mask` | `[tgt_len, tgt_len]` | decoder 因果 mask，防止看到未来 token。 |
| `output` | `[batch_size, tgt_len, en_vocab_size]` | 每个位置对英文词表的 logits。 |

---

## 7. 训练入口：`src/train.py`

`train.py` 当前完成训练前的对象初始化，还没有写完整 epoch/batch 训练循环。

### 7.1 当前流程

```mermaid
flowchart TD
    A[选择 device<br/>cuda/cpu] --> B[加载 zh/en tokenizer]
    B --> C[读取 vocab_size 和 pad_token_id]
    C --> D[创建 TranslationModel]
    D --> E[model.to(device)]
    E --> F[get_dataloader]
    F --> G[CrossEntropyLoss]
    G --> H[Adam optimizer]
```

核心代码：

```python
zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / 'zh_vocab.txt')
en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / 'en_vocab.txt')

model = TranslationModel(
    zh_vocab_size=zh_tokenizer.vocab_size,
    zh_pad_index=zh_tokenizer.pad_token_id,
    en_vocab_size=en_tokenizer.vocab_size,
    en_pad_index=en_tokenizer.pad_token_id
).to(device)

dataloader = get_dataloader()
loss_fn = CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_id)
optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
```

### 7.2 为什么使用 `vocab_size`

`nn.Embedding` 需要知道词表大小：

```python
nn.Embedding(num_embeddings=zh_vocab_size, embedding_dim=DIM_MODEL)
```

所以 tokenizer 里保存了：

```python
self.vocab_size = len(self.vocab)
```

训练时可以直接使用：

```python
zh_tokenizer.vocab_size
en_tokenizer.vocab_size
```

### 7.3 为什么 loss 要忽略 `<pad>`

batch 中不同句子长度不同，短句会被 padding 到同一长度。padding 位置不是真实预测目标，所以损失函数要忽略：

```python
loss_fn = CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_id)
```

由于 `<pad>` 固定是词表第 0 个 token，所以当前一般等价于：

```python
ignore_index = 0
```

---

## 8. 当前完整数据流

```mermaid
flowchart TD
    A[data/raw/cmn.txt<br/>原始文本] --> B[src/process.py]
    B --> C[train_test_split]
    C --> D[训练集构建词表]
    D --> E[models/zh_vocab.txt]
    D --> F[models/en_vocab.txt]

    E --> G[ChineseTokenizer.from_vocab]
    F --> H[EnglishTokenizer.from_vocab]
    G --> I[中文 encode<br/>不加 sos/eos]
    H --> J[英文 encode<br/>加 sos/eos]
    I --> K[data/processed/train.jsonl]
    J --> K

    K --> L[src/dataset.py]
    L --> M[encoder_input = zh]
    L --> N[decoder_input = en[:-1]]
    L --> O[label = en[1:]]

    M --> P[src/model.py<br/>Transformer encoder]
    N --> Q[src/model.py<br/>Transformer decoder]
    P --> Q
    Q --> R[linear]
    R --> S[logits]
    S --> T[CrossEntropyLoss]
```

---

## 9. 方法表

| 方法/函数 | 所属文件/类 | 作用 |
| --- | --- | --- |
| `process()` | `src/process.py` | 读取原始语料，划分数据集，构建词表，保存 id JSONL。 |
| `BaseTokenizer.__init__()` | `src/tokenizer.py` | 初始化词表、词表大小、token/id 双向映射和特殊 token id。 |
| `BaseTokenizer.__len__()` | `src/tokenizer.py` | 返回词表大小，支持 `len(tokenizer)`。 |
| `BaseTokenizer.build_vocab()` | `src/tokenizer.py` | 统计唯一 token，加入特殊 token，写入词表文件。 |
| `BaseTokenizer.from_vocab()` | `src/tokenizer.py` | 从词表文件加载对应 tokenizer 实例。 |
| `BaseTokenizer.encode()` | `src/tokenizer.py` | 原始句子 -> token -> token id。 |
| `BaseTokenizer.decode()` | `src/tokenizer.py` | token id -> token -> 原始字符串。 |
| `ChineseTokenizer.tokenize()` | `src/tokenizer.py` | 中文按字符切分。 |
| `EnglishTokenizer.tokenize()` | `src/tokenizer.py` | 英文按 Treebank 规则切分。 |
| `TranslationDataset.__getitem__()` | `src/dataset.py` | 返回 `encoder_input`、`decoder_input`、`label`。 |
| `collate_fn()` | `src/dataset.py` | 对 batch 内变长序列做 padding。 |
| `get_dataloader()` | `src/dataset.py` | 创建训练集或测试集 DataLoader。 |
| `PositionEncoding.forward()` | `src/model.py` | 给 embedding 加位置编码。 |
| `TranslationModel.forward()` | `src/model.py` | 完整 encoder-decoder 前向传播。 |
| `TranslationModel.encode()` | `src/model.py` | 编码中文源端序列。 |
| `TranslationModel.decode()` | `src/model.py` | 解码英文目标端序列。 |
| `train()` | `src/train.py` | 初始化 device、tokenizer、model、dataloader、loss、optimizer。 |

---

## 10. 关键变量表

### 10.1 词表与 tokenizer

| 变量 | 位置 | 作用 |
| --- | --- | --- |
| `pad_token` | `BaseTokenizer` | padding token，当前 id 通常为 0。 |
| `unk_token` | `BaseTokenizer` | 未登录 token。 |
| `sos_token` | `BaseTokenizer` | 目标序列开始 token。 |
| `eos_token` | `BaseTokenizer` | 目标序列结束 token。 |
| `vocab` | `BaseTokenizer` | token 列表。 |
| `vocab_size` | `BaseTokenizer` | 词表大小。 |
| `word2id` | `BaseTokenizer` | token 到 id 的映射。 |
| `id2word` | `BaseTokenizer` | id 到 token 的映射。 |

### 10.2 数据集张量

| 变量 | 位置 | 形状 | 作用 |
| --- | --- | --- | --- |
| `encoder_input` | `TranslationDataset.__getitem__` | `[src_len]` | 单条中文源端输入。 |
| `decoder_input` | `TranslationDataset.__getitem__` | `[tgt_len]` | 单条英文 decoder 输入。 |
| `label` | `TranslationDataset.__getitem__` | `[tgt_len]` | 单条英文监督标签。 |
| `encoder_inputs_tensor` | `collate_fn` | `[batch_size, src_len]` | batch 中文源端输入。 |
| `decoder_inputs_tensor` | `collate_fn` | `[batch_size, tgt_len]` | batch 英文 decoder 输入。 |
| `labels_tensor` | `collate_fn` | `[batch_size, tgt_len]` | batch 英文监督标签。 |

### 10.3 模型张量

| 变量 | 位置 | 形状 | 作用 |
| --- | --- | --- | --- |
| `src_embed` | `TranslationModel.encode()` | `[batch_size, src_len, DIM_MODEL]` | 中文 embedding + 位置编码。 |
| `memory` | `TranslationModel.encode()` | `[batch_size, src_len, DIM_MODEL]` | encoder 输出。 |
| `tgt_embed` | `TranslationModel.decode()` | `[batch_size, tgt_len, DIM_MODEL]` | 英文 decoder 输入 embedding + 位置编码。 |
| `output` | `TranslationModel.decode()` | `[batch_size, tgt_len, en_vocab_size]` | 英文词表 logits。 |

---

## 11. 当前还需要继续补充的训练逻辑

`train.py` 当前只完成了训练对象初始化，还没有真正执行训练。后续完整训练循环通常需要补：

1. 遍历 epoch；
2. 遍历 dataloader；
3. 把 `encoder_inputs`、`decoder_inputs`、`labels` 移动到 `device`；
4. 构造：
   - `src_key_padding_mask = encoder_inputs == zh_tokenizer.pad_token_id`；
   - `tgt_mask = nn.Transformer.generate_square_subsequent_mask(tgt_len)`；
5. 调用模型：
   ```python
   logits = model(encoder_inputs, src_key_padding_mask, decoder_inputs, tgt_mask)
   ```
6. 调整 logits/labels 形状后计算 loss；
7. `loss.backward()`；
8. `optimizer.step()`；
9. 保存模型。

一句话概括：

> 当前代码已经打通了“原始语料 -> 词表 -> id 数据 -> DataLoader -> 模型初始化”的主链路；下一步主要是补全 `train.py` 中的真实训练循环。
