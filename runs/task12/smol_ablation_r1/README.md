# Task 12 · 单步动作专家的四组消融

沿用 [Task 11](../../task11/smol_profile_r1/README.md) 的环境和 40 份样本，保留 PyTorch 视觉语言前缀、采样器、十轮 Euler 更新与官方前后处理。仅替换 denoise_step。TensorRT 11.5.0.63 直接读取图中类型。专家层参数包括 BF16 和 FP32，此处没有全模型 FP16 转换。batch 固定为 1，前缀长度 177，动作状态 [1,50,32]，速度场同形状。

## 复现

按 Task 11 设置 PYTHONPATH，工作目录为独立 checkout 根目录，父目录作为临时构建目录，使用前确认其中没有同名文件。需要可用的 CUDA、trtexec、ONNX 及本地模型缓存。

```bash
exp=runs/task12/smol_ablation_r1
python -m pytest -q "$exp/test_gate.py"
python "$exp/export_step.py"
python "$exp/build.py"
python "$exp/compare.py"
python "$exp/score.py"
```

- [expert.py](expert.py) 只在一个采样请求内缓存 8 个交叉注意力层的 16 个投影。每个请求 16 次实际计算、144 次复用，finally 清空。此实验适配单推理工作线程。
- [export_step.py](export_step.py) 把 16 层动态缓存摊平为 32 个张量，导出前用同一组真实输入检查速度场一致。原图路径每步在专家内部算投影，预投影路径在外部先算一次，交叉层投影变为恒等映射。自注意力仍然基于原始前缀。
- [build.py](build.py) 修复旧版导出路径遗漏的布尔常量累加类型提升。原图的 CumSum_1 在 ONNX full_check 和 TRT 解析阶段都报输入类型错误，显式 Cast 至 INT64 后重新检查、构建。
- [runtime_step.py](runtime_step.py) 按当前请求的缓存对象绑定前缀，检查类型与尺寸，使用当前 CUDA 流执行。计时包含前缀整理、绑定、预投影、每步输入输出及 CPU 后处理。前缀掩码和缓存的生命周期限于该采样请求。

## 结果

各组按轮次轮换顺序，每组每轮先预热 10 次再测 40 次，4 轮共 160 次。采用非默认流。每组使用相同的观测、显式噪声和采样步数。计时与逐步探针分开。这里的完整管线从已解码观测到 CPU 端 10 步动作，排除网络和显式噪声生成。

| 路径 | P50 / P95 / P99 ms | 完整 50 步最坏相对 L2 | 最终 10 步最大绝对差 | 通过帧 |
|---|---|---:|---:|---:|
| PyTorch | 103.66 / 108.20 / 109.51 | 参考 | 参考 | — |
| PyTorch + 投影复用 | 100.31 / 107.08 / 108.27 | 0 | 0 | 40/40 |
| TRT 单步专家 | 48.83 / 50.76 / 51.48 | 0.2493% | 0.003038 | 40/40 |
| TRT + 外部预投影 | 46.86 / 48.80 / 49.42 | 1.1830% | 0.003854 | 39/40 |

TRT 单步专家相对 PyTorch 的管线 P50 加速约 2.12 倍。PyTorch 投影复用完全一致，但一轮慢于原生，未观察到稳定的大幅提速。外部预投影在 p4 的完整序列超出 [实验门槛](protocol.md)，仅检查最终前缀会漏掉这个偏差。该组没有进入在线测试。尚未定位 p4 偏差的具体算子。每轮速度场差异沿两条各自积分轨迹测得，会混入先前轮次误差。

[原始测量](timing.json) · [逐帧误差](gate.json) · [复算结果](summary.json) · [双机回归](../../task13/smol_online_r1/README.md)

峰值字段仅统计 PyTorch allocator，不含全部 TensorRT 分配。四轮重复使用同一轨迹；单个组的 160 次计时不代表 160 个独立场景。

## 本次构建 SHA-256

| 文件 | SHA-256 |
|---|---|
| plain.checked.onnx | e440ead2e35fce8ac173bed4039a3d61d01123d66767a286763b0d4ed93be30f |
| plain.plan | c6eac6c064215031f5c6b9396eefe7df6689b91e309c389b06f5cce1b046b8c2 |
| projected.checked.onnx | 20b51e4b468597da68c18e2a53c3645be981b4e81b11f0fdbaeff7a1d6539773 |
| projected.plan | 29a9a2b9393b7886ea11f7cf0c1a7472f3bccfd3a33052506c864436607dab31 |
