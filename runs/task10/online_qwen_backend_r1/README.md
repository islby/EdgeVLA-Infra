# 在线 Qwen 监控后端配对试验

LIBERO goal 3，初态 1，seed 0，10 Hz，允许发送时采图，每 10 步安排一次，qwen_min_actions 固定为 8。先 Transformers、再 TensorRT-LLM，各跑一局。每局重启 SmolVLA 和本地规划器，在首次真实策略调用前固定 Torch 种子。两组使用相同的 Transformers 开局规划和目标复核；实验入口仅在 trt 组把执行中的 camera_agent JPEG 发送到 Spark 本机 18321 端口，使用同一问题和 checkpoint。两组均保留本地 Qwen 规划器与已预热的 TensorRT-LLM 服务。Transformers 对照走原有进程内视觉路径。因此比较的是两种实际部署路径，包括 HTTP 服务开销。[实验入口](serve_trial.py) · [离线对照](../qwen_backend_r1/README.md)

| 指标 | Transformers | TensorRT-LLM |
|---|---:|---:|
| 成功 / 步数 / 奖励 | 1 / 180 / 1 | 1 / 180 / 1 |
| 视觉回复 / 采图 | 18 / 19 | 18 / 19 |
| 采图到回复 P95（控制步） | 5.15 | 5.00 |
| Ubuntu 视觉请求 RTT P95（ms） | 414.17 | 450.93 |
| ROS 策略 RTT P95 / P99（ms） | 249.49 / 252.87 | 213.96 / 237.99 |
| 启动后动作队列耗尽等待（ms） | 0 | 0 |

每组 45 次策略回复。两组终帧均在 episode 结束时保存，视觉滞后只计收到回复的 18 帧。步数滞后按采图和接收时的已执行动作数相减，P95 线性插值；毫秒 RTT 按墙钟计。两项指标可往不同方向变化。这一对运行未观察到高层提前一个控制步。策略尾延迟下降是单局观察，尚不足以判断稳定收益。[逐组汇总](summary.json)
