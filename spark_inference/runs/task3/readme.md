# Task 3 · ACT 纯模型导出边界与 PyTorch 延迟分解

**结论。** Spark 上的 ACT 导出 wrapper 与原推理路径在 20 条固定观测上逐元素一致。两次独立的 10 帧采集均显示，模型前向约占策略管线主机墙钟时间的 72%。下一步可以用这组样本验证 ONNX 导出的数值等价性。

已确认当前 checkpoint 的三张量模型入口，以及原始模型动作和服务最终动作的边界。下表来自固定样本 `frame_000000.npz`（observation ID 1）的 Spark 实测，沿用 [Task 2 基线](../task2/readme.md) 的模型版本。[单帧 I/O 记录](act_io_frame_000000.json)

| 观测位置 | 这次实际看到的结果 | 工程含义 |
|---|---|---|
| `1_codec_output` | 两张图都是 `[1, 3, 256, 256]`，状态是 `[1, 8]`，三者均为 `float32 / cuda:0` | 到 codec 返回时，图像和状态都已上 GPU。后续做分阶段计时，输入的 H2D 应从 codec 里查。 |
| `2_preprocessor_output` → `3a_model_input` | 三个张量的键、shape、dtype、device 一致，另外还有 `action=None`、`next.*` 和 `info` | 对这三个已经在 `cuda:0` 的张量，wrapper 后续再执行 `.to(self.device)` 不需要跨设备搬运。preprocessor 仍可能做了归一化等数值变换，元数据相同不足以判断。 |
| `3b_model_output` | `float32 / cuda:0`，形状 `[1, 100, 7]` | batch 为 1，一次预测 100 步，每步 7 维。这是导出 wrapper 返回的**原始动作输出**。 |
| `4a_postprocessor_input` → `4b_postprocessor_output` | `action` 进入和离开 postprocessor 时都是 `[1, 100, 7] / float32 / cpu` | **D2H 的位置已经锁定**：发生在模型返回后、调用 postprocessor 前，对应现有代码的 `action_tensor.cpu()`。后处理是否改变了动作数值，要另做数值对照。 |
| `wrapper_return` | `[100, 7] / float32 / cpu` | batch 维是在 postprocessor 返回后由 `action_tensor[0]` 去掉的。现有 `predict_action_chunk()` 应继续保持这个返回契约。 |

## 20 帧输入对照

每帧只做一次官方预处理。同一 FP32 模型分别接收完整 batch，以及只保留 `observation.images.image`（主相机）、`observation.images.image2`（腕部相机）、`observation.state` 的 batch。脚本先检查完整输入重复调用的结果，再在 GPU 原始输出 `[1, 100, 7]` 处比较两条路径的形状、有限值和误差。[对照脚本](../../edgevla_client/scripts/check_act_minimal_batch.py)

Spark 运行时报告的终端摘要：

```text
PASS: 20 samples  worst_max_abs=0  average_mean_abs=0
```

在这组样本上，去掉附加字段后，20 × 100 × 7 = **14,000 个动作分量逐元素相等**。这支持将导出接口定义为 `forward(image_main, image_wrist, state) -> actions`：输入取自官方 preprocessor 的输出，返回 GPU 上带 batch 维的原始动作。官方 postprocessor 和移除 batch 维的步骤仍属于服务 wrapper。

从仓库根目录可复核这组对照：

```bash
TASK2=spark_inference/runs/task2
python -m edgevla_client.scripts.check_act_minimal_batch \
  --config config/runtime.yaml --samples "$TASK2/samples20_r1" \
  --manifest "$TASK2/benchmark_r1/manifest.json" --atol 0 --rtol 0
```

## 导出 wrapper 验收

checkpoint 为 `AmberHyunKIM/act_libero_goal_task0`，revision 为 `4db937e8de09123dd9b5707ab7704710000b5f25`。在 Spark 上，三个测试均通过：

| 对照 | 实测结果 |
|---|---|
| 单帧，原路径与导出 wrapper | GPU 原始动作和 CPU 最终动作的最大绝对误差均为 0 |
| 全部 20 帧，原路径与导出 wrapper | 两个输出边界的最坏最大绝对误差均为 0 |
| 同一 wrapper 连续输入 A → B → A | 两次 A 的原始动作最大绝对误差为 0，本次序列未观察到上次调用影响输出 |

导出图从**已完成官方预处理的三个张量**开始，到 GPU 上的原始动作结束。观测解码、张量准备和官方 preprocessor 负责生成相同的模型输入；动作回 CPU、官方 postprocessor 和去 batch 维负责恢复服务输出契约。这些步骤位于导出图外，后续对照后端时可以共用。[wrapper 实现](../../edgevla_client/policies/act_export_wrapper.py) · [契约测试](../../edgevla_client/test/test_act_export_wrapper.py) · [Spark 测试日志](act_export_wrapper_r1.log)

## 五个阶段的时间

`profile_act.py` 在同一段推理代码上分别用 `record_function` 和 NVTX 标记五段，并用 `frame_000` 至 `frame_009` 标记外层调用。下表为两次独立采集各自的 **10 帧算术平均**，单位为毫秒。每一列都度量主机线程进入和退出区间的墙钟时间，包含调用期间的等待。[阶段标记与采集脚本](../../edgevla_client/scripts/profile_act.py)

| 区间 | PyTorch Profiler | Nsight Systems | 计时边界 |
|---|---:|---:|---|
| `prepare_for_model` | 2.423 | 1.011 | 已解码观测 → 模型输入张量，含输入上设备 |
| `preprocessor` | 0.193 | 0.204 | 官方预处理及对输出张量调用 `.to(device)` |
| **`act_forward`** | **8.580** | **6.574** | 调用模型的 `predict_action_chunk(batch)` 到返回 |
| `actions_to_cpu` | 0.603 | 1.137 | `raw_actions.cpu()` 到 CPU 动作可用 |
| `postprocessor` | 0.083 | 0.145 | 官方后处理、去 batch 维并返回 NumPy 数组 |
| **完整帧** | **11.949** | **9.158** | 包含五段及段间开销，采集末尾的同步位于帧外 |

**如何复算。** PyTorch 取同名 `user_annotation` 的 `dur`（微秒），求平均后除以 1000。例如算子表中 `act_forward` 的 CPU total 为 85.796 ms，除以 10 次调用得到 8.580 ms。Nsight 从 SQLite 的 `NVTX_EVENTS` 按区间名称取 `AVG(end - start) / 1e6`（纳秒转毫秒）；外层十个 `frame_*` 归到同一组。[算子表](profile_r1/operators.txt)

### 哪些工作值得优化

- **模型前向。** Nsight 按 CUDA API 的 correlation ID 将 kernel 归到发起调用的阶段，`act_forward` 平均每帧提交 704 个 kernel，累计 GPU 执行 4.336 ms。PyTorch 算子表中，卷积 `aten::cudnn_convolution` 和矩阵乘加 `aten::addmm` 平均每帧分别占用 1.884 ms 和 1.502 ms 的自身 CUDA 时间。模型前向值得做 TensorRT 对照。主机提交和 GPU 执行有重叠，两种时间不能直接相加。
- **动作回传。** 每帧复制 `1 × 100 × 7 × 4 = 2800` 字节。Nsight 的 D2H 传输平均约 1.58 µs，而 `actions_to_cpu` 主机区间平均为 1.137 ms。CPU 离开前向区间后，最后一个前向 kernel 仍要约 0.58–0.64 ms 才结束，因此取回动作时也会等前面的 GPU 工作。
- **正式性能基线。** Task 2 的 100 次预热、1000 次测量得到 `policy_pipeline_ms` 的 P50/P95/P99 为 **7.985 / 9.158 / 9.695 ms**，从已解码观测计到 CPU 动作输出，不含网络和观测解码。对照后端时沿用这个口径。上表的 9.158 ms 是另一轮带标记采集的完整帧均值。[基线 manifest](../task2/benchmark_r1/manifest.json) · [采集与读图教程](../../../docs/learning/task3-act-profiling.md)

## Task 3 状态与 Task 4 起点

导出边界、20 帧数值对照和 eager 模型的分阶段 trace 均已有实测产物。分阶段数据目前由离线采集脚本生成；原计划列出的 `PolicyTiming` 接口尚未实现。

Task 4 从固定形状 ONNX 导出开始。先用相同预处理输入比较 PyTorch wrapper 和 ONNX Runtime 的 `[1, 100, 7]` 原始动作，单帧通过后扩大到 20 帧，再构建 FP16 engine 并记录构建环境。持久化 TensorRT 后端和整条策略管线的加速比在 Task 5 验证。

### 重新采集本地跟踪文件

仓库保留算子表和阶段统计。以下命令在 Spark 的 `spark_inference/` 下运行，输出到新目录。需要已安装 Nsight Systems，并准备好 Task 2 的样本和基线。

```bash
out=runs/task3/profile_local
mkdir -p "$out"
python -m edgevla_client.scripts.profile_act --config ../config/runtime.yaml --mode torch --out "$out"
nsys profile --trace=cuda,nvtx -o "$out/act_pipeline" python -m edgevla_client.scripts.profile_act --config ../config/runtime.yaml --mode nsys --out "$out"
nsys export --type sqlite -o "$out/act_pipeline.sqlite" "$out/act_pipeline.nsys-rep"
```
