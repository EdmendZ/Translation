"""TensorBoard 写入功能测试脚本。

这个脚本不参与翻译模型训练，只用于单独验证 TensorBoard 环境是否可用。

运行后会向 `runs/tensorboard/` 写入两条标量曲线：
- `aaa/loss`：随 step 线性增长；
- `aaa/accuracy`：随 step 按平方增长。

可以用下面的命令查看曲线：

```bash
tensorboard --logdir runs
```

如果浏览器中能看到 `aaa/loss` 和 `aaa/accuracy` 两条曲线，说明 TensorBoard 写入和读取链路正常。
"""

import time

from torch.utils.tensorboard import SummaryWriter


# 创建一个独立于正式训练日志的测试日志目录。
# 正式训练日志写入 `logs/<时间戳>/`，这里写入 `runs/tensorboard/`，避免混在一起。
writer = SummaryWriter(log_dir='./runs/tensorboard')

# 连续写入 100 个 step 的测试标量。
# 这里的数值没有模型含义，只是为了确认 TensorBoard 可以正常展示曲线。
for step in range(100):
    # loss 曲线：0, 1, 2, ...，用于观察一条线性增长的曲线。
    writer.add_scalar('aaa/loss', step, step)

    # accuracy 曲线：0, 1, 4, 9, ...，用于观察另一条不同形状的曲线。
    writer.add_scalar('aaa/accuracy', step**2, step)

    # 每秒写一次，方便运行脚本时实时观察 TensorBoard 曲线刷新。
    time.sleep(1)

# 关闭 writer，确保缓存中的 event 数据被写入磁盘。
writer.close()
