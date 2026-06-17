import time

from torch.utils.tensorboard import SummaryWriter

writer = SummaryWriter(log_dir='./runs/tensorboard')

for step in range(100):
    writer.add_scalar('aaa/loss', step, step)
    writer.add_scalar('aaa/accuracy', step**2, step)
    time.sleep(1)
writer.close()