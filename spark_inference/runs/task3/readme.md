## task3

| 观测位置 | 这次实际看到的结果 | 工程含义 |
|---|---|---|
| `1_codec_output` | 两张图都是 `[1, 3, 256, 256]`，状态是 `[1, 8]`，三者均为 `float32 / cuda:0` | 到 codec 返回时，图像和状态都已上 GPU。后续做分阶段计时，输入的 H2D 应从 codec 里查。 |
| `2_preprocessor_output` → `3a_model_input` | 三个张量的键、shape、dtype、device 一致，另外还有 `action=None`、`next.*` 和 `info` | 对这三个已经在 `cuda:0` 的张量，wrapper 后续再执行 `.to(self.device)` 不需要跨设备搬运。preprocessor 仍可能做了归一化等数值变换，元数据相同不足以判断。 |
| `3b_model_output` | `float32 / cuda:0`，形状 `[1, 100, 7]` | batch 为 1，一次预测 100 步，每步 7 维。这是未来导出 wrapper 应对齐的**原始动作输出**。 |
| `4a_postprocessor_input` → `4b_postprocessor_output` | `action` 进入和离开 postprocessor 时都是 `[1, 100, 7] / float32 / cpu` | **D2H 的位置已经锁定**：发生在模型返回后、调用 postprocessor 前，对应现有代码的 `action_tensor.cpu()`。后处理是否改变了动作数值，要另做数值对照。 |
| `wrapper_return` | `[100, 7] / float32 / cpu` | batch 维是在 postprocessor 返回后由 `action_tensor[0]` 去掉的。现有 `predict_action_chunk()` 应继续保持这个返回契约。 |