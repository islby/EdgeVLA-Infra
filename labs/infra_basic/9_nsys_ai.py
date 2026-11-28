import time
import torch

device = torch.device("cuda")
SIZE = 4096        
N    = 20
K    = 20

# ================= 核心修改点 1：提前生成数据 =================
# 避免在 for 循环里做耗时的 CPU 运算，消除 CPU 瓶颈
print("正在预生成数据...")
h_in_data = [torch.randn(SIZE, SIZE) for _ in range(N)] 
print("预生成完毕！")

# 环形缓冲区
h_in  = [torch.empty(SIZE, SIZE).pin_memory() for _ in range(K)]
h_out = [torch.empty(SIZE, SIZE).pin_memory() for _ in range(K)]
d_in  = [torch.empty(SIZE, SIZE, device=device) for _ in range(K)]
d_out = [torch.empty(SIZE, SIZE, device=device) for _ in range(K)]

s_h2d  = torch.cuda.Stream()
s_comp = torch.cuda.Stream()
s_d2h  = torch.cuda.Stream()

ev_h2d  = [torch.cuda.Event() for _ in range(K)]
ev_comp = [torch.cuda.Event() for _ in range(K)]
ev_d2h  = [torch.cuda.Event() for _ in range(K)]

# ================= 核心修改点 2：增加显存预热 =================
# 防止第一次初始化 cuBLAS / CUDA 上下文影响计时和 Nsight 视图
_a = torch.randn(1024, 1024, device=device)
_ = _a @ _a
torch.cuda.synchronize()

t0 = time.perf_counter()

for i in range(N):
    slot = i % K

    # CPU 等待该 slot 的上一轮任务完成（保护内存不被过早覆写）
    ev_h2d[slot].synchronize()
    ev_d2h[slot].synchronize()

    # ================= 核心修改点 3：极速的 CPU 拷贝 =================
    # 直接内存拷贝，耗时仅微秒级，CPU 瞬间就能把任务派发给 GPU
    h_in[slot].copy_(h_in_data[i])

    # ① 异步 H2D
    with torch.cuda.stream(s_h2d):
        s_h2d.wait_event(ev_comp[slot])
        d_in[slot].copy_(h_in[slot], non_blocking=True)
        ev_h2d[slot].record(s_h2d)

    # ② 计算
    with torch.cuda.stream(s_comp):
        s_comp.wait_event(ev_h2d[slot])
        s_comp.wait_event(ev_d2h[slot])
        torch.mm(d_in[slot], d_in[slot], out=d_out[slot])
        ev_comp[slot].record(s_comp)

    # ③ 异步 D2H
    with torch.cuda.stream(s_d2h):
        s_d2h.wait_event(ev_comp[slot])
        h_out[slot].copy_(d_out[slot], non_blocking=True)
        ev_d2h[slot].record(s_d2h)

# 循环外全局同步
torch.cuda.synchronize()
print(f"异步耗时: {(time.perf_counter() - t0) * 1000:.2f} ms")