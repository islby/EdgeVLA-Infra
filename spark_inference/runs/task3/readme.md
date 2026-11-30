# Task 3 · ACT 输入输出与导出边界（进行中）

已确认当前 checkpoint 的三张量模型入口，以及原始模型动作和服务最终动作的边界。下表来自固定样本 `frame_000000.npz`（observation ID 1）的 Spark 实测，沿用 [Task 2 基线](../task2/readme.md) 的模型版本。[单帧 I/O 记录](act_io_frame_000000.json)

| 观测位置 | 这次实际看到的结果 | 工程含义 |
|---|---|---|
| `1_codec_output` | 两张图都是 `[1, 3, 256, 256]`，状态是 `[1, 8]`，三者均为 `float32 / cuda:0` | 到 codec 返回时，图像和状态都已上 GPU。后续做分阶段计时，输入的 H2D 应从 codec 里查。 |
| `2_preprocessor_output` → `3a_model_input` | 三个张量的键、shape、dtype、device 一致，另外还有 `action=None`、`next.*` 和 `info` | 对这三个已经在 `cuda:0` 的张量，wrapper 后续再执行 `.to(self.device)` 不需要跨设备搬运。preprocessor 仍可能做了归一化等数值变换，元数据相同不足以判断。 |
| `3b_model_output` | `float32 / cuda:0`，形状 `[1, 100, 7]` | batch 为 1，一次预测 100 步，每步 7 维。这是未来导出 wrapper 应对齐的**原始动作输出**。 |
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

**待完成**：实现 `ACTExportWrapper`，用这 20 帧分别核对新 wrapper 的原始动作和经过相同后处理的最终动作；再用 PyTorch Profiler 和 Nsight Systems 定位 H2D、模型执行、D2H 和同步点，解释 Task 2 测到的管线耗时。现有单帧 JSON 记录了形状、类型和设备，阶段耗时要由 trace 测量。
