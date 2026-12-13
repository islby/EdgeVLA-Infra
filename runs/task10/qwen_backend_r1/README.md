# Qwen 单图后端对照

图像来自 Task 10 在线 buffer 组，包括最后一张已采集但未在线发送的终帧。共 19 张原生 768×768 JPEG。使用相同 revision 的 Qwen2.5-VL-3B-Instruct、线上上层抽屉提示、camera_agent 标签、BF16、贪心解码和最多 48 个新 token。Spark 上独立运行 Qwen，先预热 5 次，再按固定顺序重复 3 轮。计时包含 JPEG 解码、输入准备、生成和文本解码，不含模型加载、ZMQ、动作队列等待及 SmolVLA。

Transformers 单图 57 次：P50 379.51 ms，P95 404.38 ms。图像哈希、完整提示、原始回答及逐次延迟见 [transformers.json](transformers.json)。这些回答用于后端一致性比较，不代表视觉真值。

TensorRT-LLM 单图结果见下文。Spark 的现有 act_env 未安装 tensorrt-llm；当前 SSH 用户无 Docker socket 权限。在线对照固定 qwen_min_actions=8，并同时报告采图数量及回复数。[两组闭环结果](../online_qwen_backend_r1/README.md)

已补充本机多模态服务回放入口。服务需自行固定同一 checkpoint revision、BF16 和聊天模板，并检查视觉编码或前缀缓存设置。回放客户端预构造 JPEG 请求，按原顺序预热 5 帧、测 57 次，报告完整原答及逐次一致性。服务端点本机 HTTP 往返计时与已有进程内 Transformers 的计时边界不同，不能直接归因为模型内核加速。公平的服务级对比可给两端运行相同客户端。

```bash
python runs/task10/qwen_backend_r1/benchmark_service.py --port 18321 --model "$SERVED_MODEL_ID" --output trt_service_run.json
```

### Spark 本机 HTTP 对照

[Transformers 服务](transformers_service_control.py) 使用项目已有的 Qwen Agent。19 张图各测 3 次，单图 HTTP 往返 P50 为 **383.88 ms**，P95 为 **397.83 ms**。57 次回答去除首尾空白后，全部与进程内基线一致。TensorRT-LLM 使用同一客户端与这组结果对照。[逐次记录](transformers_service.json)

在具备 Docker 权限的 Spark 终端运行 `bash runs/task10/qwen_backend_r1/start_trt_benchmark.sh`。脚本只读挂载指定 revision 的模型缓存，服务监听本机 18321 端口。在另一终端通过 `curl -fsS http://127.0.0.1:18321/v1/models` 获取服务公布的模型 ID，赋给上方命令的 `SERVED_MODEL_ID`。记录实际容器镜像 digest、服务精度与缓存配置，尤其注意重复图像可能命中缓存。

TensorRT-LLM 已完成相同客户端的回放。5 次预热、57 次正式请求，P50 为 **306.45 ms**，P95 为 **350.27 ms**，分别节省 77.43 ms 和 47.56 ms；57 次原答与 Transformers 均一致。计时覆盖完整 HTTP 请求及回复，重复图片的缓存命中情况未单独测量。[逐次结果](trt_service_r1.json)
