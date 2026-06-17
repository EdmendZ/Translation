# 代码逻辑说明

本文档说明当前项目的**核心代码关系**：路径配置、数据预处理、分词器、数据集、Transformer 模型和训练入口。

当前项目目标是构建一个入门版中译英 Transformer 训练链路：

```text
原始英中平行语料 -> 构建词表 -> 编码成 token id -> DataLoader -> Transformer 训练 -> TensorBoard 日志/最佳模型保存
```

---

## 1. 当前核心逻辑总览

这张图不按“哪个文件调用哪个文件”来画，而是按**一条翻译样本在训练中如何变化**来理解：

```mermaid
flowchart TD
    A["一条平行语料<br/>中文句子 zh_text<br/>英文句子 en_text"]

    A --> B["训练集语料"]
    B --> C["统计中文 token<br/>统计英文 token"]
    C --> D["中文词表 zh_vocab<br/>token 到 id"]
    C --> E["英文词表 en_vocab<br/>token 到 id"]

    A --> F["源端中文处理"]
    F --> F1["按字符切分<br/>我 爱 北 京"]
    F1 --> F2["查中文词表"]
    D --> F2
    F2 --> F3["encoder_input<br/>中文 id 序列"]

    A --> G["目标端英文处理"]
    G --> G1["Treebank 分词<br/>I love Beijing ."]
    G1 --> G2["加入序列边界<br/>SOS I love Beijing . EOS"]
    G2 --> G3["查英文词表"]
    E --> G3
    G3 --> G4["完整英文 id 序列"]

    G4 --> H1["decoder_input<br/>英文序列去掉最后一个 token"]
    G4 --> H2["label<br/>英文序列去掉第一个 token"]

    F3 --> I["按 batch padding"]
    H1 --> I
    H2 --> I

    I --> J["Transformer encoder-decoder"]
    J --> K["logits<br/>每个位置预测英文词表分布"]
    K --> L["和 label 计算 loss"]
    L --> M["反向传播更新参数"]
```

核心理解：

- 中文句子是**源端输入**，进入 encoder；
- 英文句子是**目标端监督信号**，先加 `<sos>/<eos>`，再拆成 `decoder_input` 和 `label`；
- `decoder_input` 告诉模型“目前已经看到了什么英文前缀”；
- `label` 告诉模型“下一步应该预测什么 token”；
- 模型输出的 logits 会和 `label` 对齐计算损失。

| 模块 | 核心作用 | 关键输出/对象 |
| --- | --- | --- |
| `src/config.py` | 集中管理路径、训练参数、模型参数 | `DATA_DIR`、`MODELS_DIR`、`LOGS_DIR`、`BATCH_SIZE`、`NUM_EPOCHS`、`DIM_MODEL` 等 |
| `src/tokenizer.py` | 构建词表，完成文本、token、id 之间的转换 | `ChineseTokenizer`、`EnglishTokenizer`、`vocab_size` |
| `src/process.py` | 读取原始语料，划分数据集，构建词表，保存 id 数据 | `zh_vocab.txt`、`en_vocab.txt`、`train.jsonl`、`test.jsonl` |
| `src/dataset.py` | 读取 id 数据，构造 encoder/decoder 输入和 label | `encoder_inputs`、`decoder_inputs`、`labels` |
| `src/model.py` | 定义 Transformer 中译英模型 | `TranslationModel` |
| `src/train.py` | 加载词表、创建模型、执行训练循环、写入 TensorBoard、保存最佳模型 | `avg_loss`、`logs/<timestamp>/`、`best_model.pt` |

---

## 2. 配置模块：`src/config.py`

`config.py` 把项目中会被多个模块复用的路径和超参数集中放在一起。

### 2.1 路径参数

| 变量 | 当前值/来源 | 作用 |
| --- | --- | --- |
| `ROOT_DIR` | `Path(__file__).resolve().parents[1]` | 项目根目录。 |
| `DATA_DIR` | `ROOT_DIR / 'data'` | 数据目录，包含 `raw/` 和 `processed/`。 |
| `MODELS_DIR` | `ROOT_DIR / 'models'` | 保存词表文件和训练过程中产生的最佳模型权重。 |
| `LOGS_DIR` | `ROOT_DIR / 'logs'` | TensorBoard 训练日志目录，每次训练会创建一个按时间命名的子目录。 |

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
flowchart TD
    B["BaseTokenizer<br/>通用词表和编码逻辑"]
    B --> B1["特殊 token<br/>PAD UNK SOS EOS"]
    B --> B2["词表属性<br/>vocab 和 vocab_size"]
    B --> B3["映射关系<br/>word2id 和 id2word"]
    B --> B4["通用方法<br/>build_vocab from_vocab encode decode"]

    B --> C["ChineseTokenizer<br/>中文规则"]
    C --> C1["tokenize<br/>按字符切分"]
    C --> C2["detokenize<br/>直接拼接字符"]

    B --> E["EnglishTokenizer<br/>英文规则"]
    E --> E1["tokenize<br/>Treebank 分词"]
    E --> E2["detokenize<br/>Treebank 还原"]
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
    participant P as process
    participant T as Tokenizer
    participant F as vocab_file

    P->>T: build_vocab(sentences, vocab_file)
    loop 每个句子
        T->>T: tokenize(sentence)
        T->>T: unique_tokens.update(tokens)
    end
    T->>T: 加入 PAD UNK SOS EOS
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
    participant U as caller
    participant T as tokenizer
    participant M as word2id

    U->>T: encode(sentence, add_sos_eos)
    T->>T: tokenize(sentence)
    T->>T: 可选添加 SOS 和 EOS
    T->>M: 查询每个 token 的 id
    M-->>T: id 列表
    T-->>U: list of int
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
    A["原始平行句子<br/>zh_text 和 en_text"]

    subgraph V["建立查表规则"]
        A --> V1["只看训练集"]
        V1 --> V2["中文分词<br/>统计唯一字符"]
        V1 --> V3["英文分词<br/>统计唯一单词和标点"]
        V2 --> V4["中文词表<br/>字符到 id"]
        V3 --> V5["英文词表<br/>token 到 id"]
    end

    subgraph E["把文本变成数字"]
        A --> E1["中文源句子"]
        E1 --> E2["字符级 tokenize"]
        E2 --> E3["查中文词表"]
        V4 --> E3
        E3 --> E4["zh ids<br/>encoder 看到的内容"]

        A --> E5["英文目标句子"]
        E5 --> E6["英文 tokenize"]
        E6 --> E7["加入 SOS 和 EOS"]
        E7 --> E8["查英文词表"]
        V5 --> E8
        E8 --> E9["en ids<br/>完整目标序列"]
    end

    subgraph T["拆分目标序列"]
        E9 --> T1["decoder_input<br/>英文序列去掉最后一个 token"]
        E9 --> T2["label<br/>英文序列去掉第一个 token"]
    end

    E4 --> O["保存一条训练样本<br/>包含 zh ids 和 en ids"]
    E9 --> O
```

这张图的重点不是“保存到哪个文件”，而是三层逻辑：

1. 先用训练集建立词表，也就是建立 `token -> id` 的查表规则；
2. 再把中文源句子和英文目标句子都变成整数 id；
3. 训练时英文目标序列会被拆成 decoder 输入和 label。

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
    A["中文 id 序列<br/>encoder_input"] --> B["中文 Embedding<br/>把 id 变成向量"]
    B --> C["加位置编码<br/>让模型知道顺序"]
    C --> D["Transformer Encoder"]
    D --> E["memory<br/>整句中文的上下文表示"]

    F["英文前缀 id 序列<br/>decoder_input"] --> G["英文 Embedding<br/>把 id 变成向量"]
    G --> H["加位置编码"]
    H --> I["Masked Self Attention<br/>只能看当前位置之前的英文"]
    E --> J["Cross Attention<br/>参考中文语义"]
    I --> J
    J --> K["Decoder 输出隐藏状态"]
    K --> L["Linear 分类层"]
    L --> M["logits<br/>每个位置对英文词表打分"]

    N["label<br/>真正的下一个英文 token"] --> O["CrossEntropyLoss"]
    M --> O
```

理解这张图时可以把模型看成在做一件事：

> 给定中文整句 + 已经生成的英文前缀，预测英文的下一个 token。

例如目标句子是：

```text
<sos> I love you <eos>
```

训练时某些位置的关系是：

| decoder 已看到 | label 要预测 |
| --- | --- |
| `<sos>` | `I` |
| `<sos> I` | `love` |
| `<sos> I love` | `you` |
| `<sos> I love you` | `<eos>` |

所以 decoder 不是一次“直接背答案”，而是在每个位置学习：

```text
中文语义 + 英文前缀 -> 下一个英文 token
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
    A["选择 device<br/>cuda 或 cpu"] --> B["加载 zh 和 en tokenizer"]
    B --> C["读取 vocab_size 和 pad_token_id"]
    C --> D["创建 TranslationModel"]
    D --> E["移动模型到 device"]
    E --> F["创建 DataLoader"]
    F --> G["创建 CrossEntropyLoss"]
    G --> H["创建 Adam optimizer"]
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
    A["一个 batch 的样本"]

    A --> B["encoder_inputs<br/>中文 id 矩阵<br/>batch x src_len"]
    A --> C["decoder_inputs<br/>英文前缀 id 矩阵<br/>batch x tgt_len"]
    A --> D["labels<br/>英文答案 id 矩阵<br/>batch x tgt_len"]

    B --> E["src_key_padding_mask<br/>标记中文 padding 位置"]
    C --> F["tgt_mask<br/>遮住未来英文 token"]

    B --> G["Encoder<br/>理解整句中文"]
    E --> G
    G --> H["memory<br/>中文上下文表示"]

    C --> I["Decoder<br/>根据英文前缀生成预测"]
    F --> I
    H --> I
    E --> I

    I --> J["Linear"]
    J --> K["logits<br/>batch x tgt_len x en_vocab_size"]

    K --> L["reshape logits"]
    D --> M["reshape labels"]
    L --> N["CrossEntropyLoss"]
    M --> N

    N --> O["loss"]
    O --> P["backward"]
    P --> Q["optimizer step"]
```

这张图对应后续完整训练循环中的核心逻辑：

1. `encoder_inputs` 给 encoder 看中文；
2. `decoder_inputs` 给 decoder 看英文前缀；
3. `labels` 是 decoder 每个位置应该预测的答案；
4. `src_key_padding_mask` 避免模型关注中文 padding；
5. `tgt_mask` 避免 decoder 偷看未来英文；
6. `logits` 和 `labels` 对齐计算 loss；
7. loss 反向传播更新模型参数。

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

![](https://blogtryhardzhang214top.oss-cn-shenzhen.aliyuncs.com/blogcontentimage/20260617093049081.png)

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
