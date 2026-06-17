"""项目入口文件。

当前项目的主要功能集中在 `src/` 目录中：
- `src.process` 负责读取英中平行语料、划分数据集、构建词表并生成 JSONL；
- `src.tokenizer` 负责把文本拆成 token，并在 token 与数字 id 之间转换；
- `src.dataset` 负责把已编码数据组织成 PyTorch DataLoader；
- `src.model` 负责定义 Transformer 中译英模型；
- `src.train` 负责训练模型、写入 TensorBoard 日志并保存最佳权重；
- `src.predict` 负责加载最佳模型并做中文到英文的贪心解码；
- `src.evaluate` 负责在测试集上计算 BLEU 分数。

这个文件暂时保留一个最小入口，后续可以改造成训练、评估、推理或数据预处理的统一命令行入口。
"""


def print_hi(name: str) -> None:
    """打印一条简单的启动提示。

    Args:
        name: 要显示在提示信息里的项目或模块名称。
    """

    print(f'Hi, {name}')


if __name__ == '__main__':
    # 直接运行 `python main.py` 时，先用这条提示确认项目入口可以正常执行。
    print_hi('ZephyrLLM translation')
