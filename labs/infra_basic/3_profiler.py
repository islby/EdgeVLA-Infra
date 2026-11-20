import torch
from torch.profiler import profile, ProfilerActivity
'''
torch.profiler 站在框架层⾯回答 哪个算⼦最耗时
算出算子级的时间
'''
model = torch.nn.Sequential(
    torch.nn.Linear(1024, 4096),
    torch.nn.ReLU(),
    torch.nn.Linear(4096, 1024)
    ).cuda()
x = torch.randn(1, 1024).cuda()

with profile(activities=[ProfilerActivity.CPU , ProfilerActivity.CUDA]) as prof:
    model(x)
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))