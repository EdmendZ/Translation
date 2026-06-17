# 代码逻辑说明

本文档说明当前项目的**核心代码关系**：路径配置、数据预处理、分词器、数据集、Transformer 模型、训练、推理和评估。

当前项目目标是构建一个入门版中译英 Transformer 训练链路：

```text
原始英中平行语料 -> 构建词表 -> 编码成 token id -> DataLoader -> Transformer 训练 -> 保存最佳模型 -> 贪心解码推理 -> BLEU 评估
```

---

## 1. 当前核心逻辑总览

这张图不按“哪个文件调用哪个文件”来画，而是按**一条翻译样本在训练、推理、评估中如何变化**来理解：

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
    M --> N["保存 best_model.pt"]

    N --> P["predict.py<br/>从 SOS 开始逐步生成英文 token"]
    P --> Q["evaluate.py<br/>预测结果与参考答案计算 BLEU"]
```

核心理解：

- 中文句子是**源端输入**，进入 encoder；
- 英文句子是**目标端监督信号**，先加 `<sos>/<eos>`，再拆成 `decoder_input` 和 `label`；
- `decoder_input` 告诉模型“目前已经看到了什么英文前缀”；
- `label` 告诉模型“下一步应该预测什么 token”；
- 训练阶段模型输出的 logits 会和 `label` 对齐计算损失；
- 推理阶段没有真实英文目标句，模型从 `<sos>` 开始，每一步选择概率最高的英文 token，直到生成 `<eos>` 或达到 `MAX_STEPS`；
- 评估阶段对测试集逐 batch 推理，并用 BLEU 比较预测 token 序列与参考 token 序列。

| 模块 | 核心作用 | 关键输出/对象 |
| --- | --- | --- |
| `src/config.py` | 集中管理路径、训练参数、模型参数和生成参数 | `DATA_DIR`、`MODELS_DIR`、`LOGS_DIR`、`BATCH_SIZE`、`NUM_EPOCHS`、`DIM_MODEL`、`MAX_STEPS` 等 |
| `src/tokenizer.py` | 构建词表，完成文本、token、id 之间的转换 | `ChineseTokenizer`、`EnglishTokenizer`、`vocab_size` |
| `src/process.py` | 读取原始语料，划分数据集，构建词表，保存 id 数据 | `zh_vocab.txt`、`en_vocab.txt`、`train.jsonl`、`test.jsonl` |
| `src/dataset.py` | 读取 id 数据，构造 encoder/decoder 输入和 label | `encoder_inputs`、`decoder_inputs`、`labels` |
| `src/model.py` | 定义 Transformer 中译英模型 | `TranslationModel` |
| `src/train.py` | 加载词表、创建模型、执行完整训练循环、写入 TensorBoard、保存最佳模型 | `avg_loss`、`logs/<timestamp>/`、`best_model.pt` |
| `test/test-tensorboard.py` | 单独验证 TensorBoard 标量日志写入和可视化环境 | `runs/tensorboard/`、`aaa/loss`、`aaa/accuracy` |
| `src/predict.py` | 加载训练好的模型，使用贪心解码生成英文翻译 | `predict_batch()`、`predict()` |
| `src/evaluate.py` | 在测试集上调用推理逻辑，计算 BLEU 分数 | `evaluate()`、`corpus_bleu` |

---

## 2. 配置模块：`src/config.py`

`config.py` 把项目中会被多个模块复用的路径和超参数集中放在一起。

### 2.1 路径参数

| 变量 | 当前值/来源 | 作用 |
| --- | --- | --- |
| `ROOT_DIR` | `Path(__file__).parents[1]` | 项目根目录。 |
| `DATA_DIR` | `ROOT_DIR / 'data'` | 数据目录，包含 `raw/` 和 `processed/`。 |
| `MODELS_DIR` | `ROOT_DIR / 'models'` | 保存词表文件和训练过程中产生的最佳模型权重。 |
| `LOGS_DIR` | `ROOT_DIR / 'logs'` | TensorBoard 训练日志目录，每次训练会创建一个按时间命名的子目录。 |

### 2.2 训练参数

| 变量 | 当前值 | 作用 |
| --- | --- | --- |
| `BATCH_SIZE` | `64` | `DataLoader` 每个 batch 的样本数。 |
| `LEARNING_RATE` | `1e-3` | Adam 优化器学习率。 |
| `NUM_EPOCHS` | `30` | 完整遍历训练集的轮数。 |

### 2.3 模型参数

| 变量 | 当前值 | 作用 |
| --- | --- | --- |
| `DIM_MODEL` | `256` | embedding、位置编码、Transformer 隐藏状态维度。 |
| `NUM_HEAD` | `4` | 多头注意力 head 数，要求 `DIM_MODEL` 能被它整除。 |
| `NUM_ENCODER_LAYERS` | `2` | Transformer encoder 层数。 |
| `NUM_DECODER_LAYERS` | `2` | Transformer decoder 层数。 |
| `DIM_FEEDFORWARD` | `4 * DIM_MODEL` | Transformer 前馈网络隐藏层维度。 |

### 2.4 生成参数

| 变量 | 当前值 | 作用 |
| --- | --- | --- |
| `MAX_STEPS` | `100` | 推理时最多生成多少个英文 token，避免模型一直不输出 `<eos>` 导致死循环。 |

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

### 3.5 编码与解码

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

    subgraph T["训练时拆分目标序列"]
        E9 --> T1["decoder_input<br/>英文序列去掉最后一个 token"]
        E9 --> T2["label<br/>英文序列去掉第一个 token"]
    end

    E4 --> O["保存一条样本<br/>包含 zh ids 和 en ids"]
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

`train.py` 当前已经包含完整训练循环，核心函数是：

- `train_one_epoch()`：训练一个 epoch；
- `train()`：初始化所有训练对象，并执行 `NUM_EPOCHS` 轮训练。

### 7.1 当前流程

```mermaid
flowchart TD
    A["选择 device<br/>cuda 或 cpu"] --> B["加载 zh 和 en tokenizer"]
    B --> C["读取 vocab_size 和 pad_token_id"]
    C --> D["创建 TranslationModel"]
    D --> E["创建 DataLoader"]
    E --> F["创建 CrossEntropyLoss<br/>忽略英文 PAD"]
    F --> G["创建 Adam optimizer"]
    G --> H["创建 TensorBoard SummaryWriter"]
    H --> I["循环 NUM_EPOCHS"]
    I --> J["train_one_epoch"]
    J --> K["写入 loss 到 TensorBoard"]
    K --> L["如果 avg_loss 更低<br/>保存 best_model.pt"]
```

核心初始化代码：

```python
zh_tokenizer = ChineseTokenizer.from_vocab(MODELS_DIR / 'zh_vocab.txt')
en_tokenizer = EnglishTokenizer.from_vocab(MODELS_DIR / 'en_vocab.txt')

model = TranslationModel(
    zh_vocab_size=zh_tokenizer.vocab_size,
    zh_pad_index=zh_tokenizer.pad_token_id,
    en_vocab_size=en_tokenizer.vocab_size,
    en_pad_index=en_tokenizer.pad_token_id
)

dataloader = get_dataloader(train=True)
loss_fn = CrossEntropyLoss(ignore_index=en_tokenizer.pad_token_id)
optimizer = Adam(model.parameters(), lr=LEARNING_RATE)
writer = SummaryWriter(log_dir=LOGS_DIR / time.strftime("%Y-%m-%d_%H-%M-%S"))
```

### 7.2 一个 batch 的训练逻辑

`train_one_epoch()` 中每个 batch 的逻辑如下：

```mermaid
flowchart TD
    A["encoder_inputs / decoder_inputs / labels"] --> B["移动到 device"]
    B --> C["src_key_padding_mask<br/>encoder_inputs == zh pad id"]
    B --> D["tgt_mask<br/>generate_square_subsequent_mask"]
    C --> E["model forward"]
    D --> E
    E --> F["outputs<br/>batch x tgt_len x en_vocab_size"]
    F --> G["reshape logits 和 labels"]
    G --> H["CrossEntropyLoss"]
    H --> I["loss.backward"]
    I --> J["optimizer.step"]
    J --> K["optimizer.zero_grad"]
    K --> L["累计 total_loss"]
```

关键代码：

```python
src_key_padding_mask = (encoder_inputs == zh_tokenizer.pad_token_id)
tgt_mask = model.transformer.generate_square_subsequent_mask(
    sz=decoder_inputs.shape[1],
    device=device
)

outputs = model(
    src=encoder_inputs,
    src_key_padding_mask=src_key_padding_mask,
    tgt=decoder_inputs,
    tgt_mask=tgt_mask
)

loss = loss_fn(outputs.reshape(-1, outputs.shape[-1]), labels.reshape(-1))
loss.backward()
optimizer.step()
optimizer.zero_grad()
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

### 7.4 模型保存与日志

训练过程中会维护：

```python
best_loss = float('inf')
```

每个 epoch 结束后：

1. 把 `avg_loss` 写入 TensorBoard：`writer.add_scalar('loss', avg_loss, epoch)`；
2. 如果当前 loss 小于历史最佳 loss，则保存模型参数到 `models/best_model.pt`。

日志目录类似：

```text
logs/2026-06-17_11-40-31/
```

查看 TensorBoard 的常用命令：

```bash
tensorboard --logdir logs
```

注意：`logs/` 是正式训练使用的 TensorBoard 日志目录；`test/test-tensorboard.py` 使用的是 `runs/tensorboard/`，只用于单独测试 TensorBoard 环境。

---

## 8. TensorBoard 测试脚本：`test/test-tensorboard.py`

`test/test-tensorboard.py` 不参与模型训练，它的作用是**单独验证 TensorBoard 日志写入和可视化环境是否正常**。

正式训练日志由 `src/train.py` 写入：

```text
logs/<时间戳>/
```

TensorBoard 测试脚本写入独立目录：

```text
runs/tensorboard/
```

这样测试日志和真实训练日志不会混在一起。

### 8.1 写入内容

脚本核心逻辑：

```python
writer = SummaryWriter(log_dir='./runs/tensorboard')

for step in range(100):
    writer.add_scalar('aaa/loss', step, step)
    writer.add_scalar('aaa/accuracy', step**2, step)
    time.sleep(1)

writer.close()
```

它会写入两条标量曲线：

| 曲线名 | 当前写入值 | 作用 |
| --- | --- | --- |
| `aaa/loss` | `step` | 线性增长曲线，用来确认标量能正常显示。 |
| `aaa/accuracy` | `step**2` | 平方增长曲线，用来确认多条曲线能正常显示。 |

这里的 `loss` 和 `accuracy` 都只是测试数据，没有真实模型含义。

### 8.2 查看方式

运行测试脚本：

```bash
python test/test-tensorboard.py
```

查看 TensorBoard：

```bash
tensorboard --logdir runs
```

如果页面中能看到 `aaa/loss` 和 `aaa/accuracy`，说明 TensorBoard 的 event 写入和读取链路正常。

---

## 9. 推理模块：`src/predict.py`

`predict.py` 负责使用训练好的 `best_model.pt` 生成英文翻译。

核心函数：

| 函数 | 作用 |
| --- | --- |
| `predict_batch()` | 接收已经 padding 的中文 id batch，返回每条样本预测出的英文 token id 列表。 |
| `predict()` | 接收中文字符串或字符串列表，完成编码、batch 推理和英文解码。 |

### 9.1 推理和训练的区别

训练时有真实英文句子，所以可以构造：

```text
decoder_input = <sos> I love you
label         = I love you <eos>
```

推理时没有真实英文句子，只能让模型自己一步一步生成：

```text
第 0 步: decoder_inputs = [<sos>]
第 1 步: 模型预测 I，拼接得到 [<sos>, I]
第 2 步: 模型预测 love，拼接得到 [<sos>, I, love]
...
直到生成 <eos> 或达到 MAX_STEPS
```

### 9.2 `predict_batch()` 流程

```mermaid
flowchart TD
    A["encoder_inputs<br/>中文 id batch"] --> B["移动到 device"]
    B --> C["model.eval + no_grad"]
    C --> D["构造 src_key_padding_mask"]
    D --> E["model.encode<br/>得到 memory"]
    E --> F["decoder_inputs 初始化为 SOS"]
    F --> G["循环 MAX_STEPS"]
    G --> H["构造 tgt_mask"]
    H --> I["model.decode"]
    I --> J["取最后一个位置 logits"]
    J --> K["argmax 得到 next_token_ids"]
    K --> L["拼接到 decoder_inputs"]
    L --> M["检查是否生成 EOS"]
    M -->|未全部完成| G
    M -->|全部完成或到上限| N["去掉 SOS/EOS<br/>返回预测 token id"]
```

关键代码：

```python
decoder_inputs = torch.full(
    size=[batch_size, 1],
    fill_value=en_tokenizer.sos_token_id,
    device=device
)

for step in range(MAX_STEPS):
    tgt_mask = model.transformer.generate_square_subsequent_mask(
        sz=decoder_inputs.shape[-1],
        device=device
    )
    logits = model.decode(memory, decoder_inputs, tgt_mask, src_key_padding_mask)
    next_token_logits = logits[:, -1, :]
    next_token_ids = torch.argmax(next_token_logits, dim=-1, keepdim=True)
    decoder_inputs = torch.cat([decoder_inputs, next_token_ids], dim=-1)
```

当前解码策略是**贪心解码**：每一步直接选择 logits 最大的 token。它实现简单，但不一定得到全局最优句子；后续可以扩展 beam search。

### 9.3 `predict()` 的输入输出

`predict()` 支持两种输入：

```python
predict('我喜欢你。', model, zh_tokenizer, en_tokenizer, device)
predict(['我喜欢你。', '我喜欢打篮球。'], model, zh_tokenizer, en_tokenizer, device)
```

如果传入单个字符串，就返回单个英文字符串；如果传入字符串列表，就返回英文字符串列表。

---

## 10. 评估模块：`src/evaluate.py`

`evaluate.py` 负责在测试集上计算 BLEU 分数。

### 10.1 当前流程

```mermaid
flowchart TD
    A["加载 tokenizer"] --> B["创建 TranslationModel"]
    B --> C["加载 models/best_model.pt"]
    C --> D["读取测试集 DataLoader"]
    D --> E["遍历测试 batch"]
    E --> F["predict_batch 生成预测 token ids"]
    E --> G["从 labels 中截取参考答案"]
    F --> H["all_predictions"]
    G --> I["all_references"]
    H --> J["corpus_bleu"]
    I --> J
    J --> K["BLEU 分数"]
```

### 10.2 BLEU 输入格式

NLTK 的 `corpus_bleu()` 需要：

```python
all_predictions = [
    [预测 token id, 预测 token id, ...],
    ...
]

all_references = [
    [[参考 token id, 参考 token id, ...]],
    ...
]
```

所以当前代码会：

1. 调用 `predict_batch()` 得到当前 batch 的预测 token id；
2. 从 `labels` 中截取 `<eos>` 前面的真实英文 token id；
3. 把预测和参考答案分别加入 `all_predictions` 和 `all_references`；
4. 最后调用 `corpus_bleu(all_references, all_predictions)`。

### 10.3 和 `predict.py` 的关系

`evaluate.py` 不重复写解码逻辑，而是复用：

```python
from src.predict import predict_batch
```

这样可以保证“单句推理”和“测试集评估”使用同一套生成逻辑。

---

## 11. 当前完整数据流

```mermaid
flowchart TD
    A["一个 batch 的训练样本"]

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
    Q --> R["保存最佳模型"]
```

训练后推理数据流：

```mermaid
flowchart TD
    A["中文文本"] --> B["zh_tokenizer.encode"]
    B --> C["pad_sequence"]
    C --> D["model.encode 得到 memory"]
    D --> E["以 SOS 初始化 decoder_inputs"]
    E --> F["循环 decode + argmax"]
    F --> G["生成英文 token id"]
    G --> H["去掉 SOS/EOS"]
    H --> I["en_tokenizer.decode"]
    I --> J["英文翻译结果"]
```

---

## 12. 方法表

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
| `TranslationModel.decode()` | `src/model.py` | 根据 encoder memory 和英文前缀解码下一步分布。 |
| `train_one_epoch()` | `src/train.py` | 训练一个 epoch，返回平均 loss。 |
| `train()` | `src/train.py` | 初始化训练对象，执行多轮训练，记录 TensorBoard，并保存最佳模型。 |
| `test/test-tensorboard.py` | `test/test-tensorboard.py` | 写入两条测试标量曲线，用于验证 TensorBoard 环境。 |
| `predict_batch()` | `src/predict.py` | 对中文 id batch 做贪心解码，返回英文 token id 序列。 |
| `predict()` | `src/predict.py` | 对中文字符串或字符串列表生成英文翻译。 |
| `evaluate()` | `src/evaluate.py` | 在测试集上推理并计算 BLEU 分数。 |

---

## 13. 关键变量表

### 13.1 词表与 tokenizer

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

### 13.2 数据集张量

| 变量 | 位置 | 形状 | 作用 |
| --- | --- | --- | --- |
| `encoder_input` | `TranslationDataset.__getitem__` | `[src_len]` | 单条中文源端输入。 |
| `decoder_input` | `TranslationDataset.__getitem__` | `[tgt_len]` | 单条英文 decoder 输入。 |
| `label` | `TranslationDataset.__getitem__` | `[tgt_len]` | 单条英文监督标签。 |
| `encoder_inputs_tensor` | `collate_fn` | `[batch_size, src_len]` | batch 中文源端输入。 |
| `decoder_inputs_tensor` | `collate_fn` | `[batch_size, tgt_len]` | batch 英文 decoder 输入。 |
| `labels_tensor` | `collate_fn` | `[batch_size, tgt_len]` | batch 英文监督标签。 |

### 13.3 模型张量

| 变量 | 位置 | 形状 | 作用 |
| --- | --- | --- | --- |
| `src_embed` | `TranslationModel.encode()` | `[batch_size, src_len, DIM_MODEL]` | 中文 embedding + 位置编码。 |
| `memory` | `TranslationModel.encode()` | `[batch_size, src_len, DIM_MODEL]` | encoder 输出。 |
| `tgt_embed` | `TranslationModel.decode()` | `[batch_size, tgt_len, DIM_MODEL]` | 英文 decoder 输入 embedding + 位置编码。 |
| `output` | `TranslationModel.decode()` | `[batch_size, tgt_len, en_vocab_size]` | 英文词表 logits。 |

### 13.4 训练与推理变量

| 变量 | 位置 | 作用 |
| --- | --- | --- |
| `src_key_padding_mask` | `train_one_epoch()` / `predict_batch()` | 标记中文 padding 位置，避免 encoder 和 cross-attention 关注无效 token。 |
| `tgt_mask` | `train_one_epoch()` / `predict_batch()` | decoder 因果 mask，防止当前位置看到未来 token。 |
| `outputs` | `train_one_epoch()` | 模型输出 logits，用于计算交叉熵。 |
| `avg_loss` | `train()` | 当前 epoch 的平均训练损失。 |
| `best_loss` | `train()` | 历史最低平均损失，用于判断是否保存最佳模型。 |
| `decoder_inputs` | `predict_batch()` | 推理时已生成的英文前缀，初始只有 `<sos>`。 |
| `next_token_ids` | `predict_batch()` | 当前步通过 `argmax` 选出的下一个英文 token id。 |
| `is_finish` | `predict_batch()` | 标记 batch 中每条样本是否已经生成 `<eos>`。 |
| `all_predictions` | `evaluate()` | 全部测试样本的预测 token id 序列。 |
| `all_references` | `evaluate()` | 全部测试样本的参考答案 token id 序列，供 BLEU 使用。 |

---

## 14. 常用运行顺序

推荐按下面顺序运行：

```bash
# 1. 预处理原始平行语料，生成词表和 JSONL 数据
python -m src.process

# 2. 训练模型，保存 logs 和 models/best_model.pt
python -m src.train

# 3. 单独测试 TensorBoard 写入是否正常，生成 runs/tensorboard/
python test/test-tensorboard.py

# 4. 使用 best_model.pt 做简单翻译测试
python -m src.predict

# 5. 在测试集上计算 BLEU
python -m src.evaluate
```

一句话概括：

> 当前代码已经打通了“原始语料 -> 词表 -> id 数据 -> DataLoader -> Transformer 训练 -> 最佳模型保存 -> 推理 -> BLEU 评估”的完整入门链路。
