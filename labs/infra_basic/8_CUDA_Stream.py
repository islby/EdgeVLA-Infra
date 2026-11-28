import torch

'''
Pinned Memory（页锁定内存） 是告诉操作系统：“这块物理内存给我锁死，不准换出硬盘，也不准挪动。”

普通内存地址不固定，显卡的搬运工（DMA引擎）不认识虚拟地址。
所以 CUDA 驱动只能偷偷在后台先拷贝到一块临时的 Pinned 区，再传给 GPU。耗时且占用 CPU。

物理地址固定，DMA 引擎可以直接从内存拉取数据，免去二次拷贝。
更关键的是：只有基于 Pinned 内存，cudaMemcpyAsync 才能实现真正的异步（CPU 把搬运任务丢给显卡后，立刻去干别的事）

尝试：
在 H2D（把图像传进 GPU）和 D2H（把 Action 传回 CPU）时，用 Pinned Memory + CUDA Stream，让 CPU 准备下一帧数据和 GPU 算当前帧同时进行，从而掩盖传输延迟
'''

stream_compute = torch.cuda.Stream()
stream_comm = torch.cuda.Stream()

# 使用PyTorch 的pin_memory 生成页锁定内存
h_data = torch.randn(1024, 1024).pin_memory()
d_buffer = torch.empty_like(h_data,device="cuda")

#在传输stream上进行异步H2D拷贝
with torch.cuda.stream(stream_comm):
    #non_blocking=True是异步拷贝的关键
    d_buffer.copy_(h_data, non_blocking=True)

#在计算stream上做其他事情
with torch.cuda.stream(stream_compute):
    stream_compute.wait_stream(stream_comm)
    result = torch.mm(d_buffer, d_buffer)

# 让默认流等待两个流结束

torch.cuda.synchronize()#阻塞 CPU，直到 GPU 上所有流的任务全部完成