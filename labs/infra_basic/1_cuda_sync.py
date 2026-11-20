import time
import torch

'''
实验A 不使⽤同步vs 正确同步

如果在没有强制CPU 等待GPU 的情况下⽤time.perf_counter()
测到的只是“提交任务”的时间，⽽不是“任务执⾏完成”的真实时间
'''
device = torch.device("cuda")
a = torch.randn(4096,4096,device=device,dtype=torch.bfloat16)

# 预热，避免首次初始化和缓存分配的影响
for _ in range(10):
    b = torch.mm(a, a)

#错误的做法：cpu掐表，不同步
t0 = time.perf_counter()
for _ in range(10):
    b = torch.mm(a, a)
naive_time = time.perf_counter()- t0

#正确做法：在计时前后强制CPU 等待GPU 执行完毕
torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(10):
    b = torch.mm(a, a)
torch.cuda.synchronize()
honest_time = time.perf_counter()- t0
'''
任何把数据从GPU搬回CPU的操作,如.item() .cpu() .numpy()
甚至打印带有CUDA张量的对象 都会隐式触发同步
'''
print(f"Naive (enqueue only): {naive_time * 1000:.2f} ms")
print(f"Honest (sync): {honest_time * 1000:.2f} ms")