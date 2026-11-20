import torch
import time
import numpy as np
'''
实验B 使⽤Event 测出P50/P95/P99 延迟
'''
#torch.cuda.synchronize() 会阻塞整个流水线
device = torch.device("cuda")
a = torch.randn(4096, 4096, device=device)
# 预热
for _ in range(50):
    _ = torch.mm(a, a)

start_event = torch.cuda.Event(enable_timing=True)
end_event = torch.cuda.Event(enable_timing=True)
timings = []

#测量100次，收集样本
for _ in range(100):
    start_event.record()
    _ = torch.mm(a,a)
    end_event.record()
    torch.cuda.synchronize() # 确保当前批次完成，收集时间
    timings.append(start_event.elapsed_time(end_event))

timings = np.array(timings)
print(f"P50: {np.percentile(timings, 50):.2f} ms")
print(f"P95: {np.percentile(timings, 95):.2f} ms")
print(f"P99: {np.percentile(timings, 99):.2f} ms")
'''
均值 (Mean)往往会掩盖偶发的⻓尾抖动 (例如GPU 降频、上下⽂切换)。
在实时机器⼈控制中，P99 延迟才是决定会不会卡顿的关键指标
'''