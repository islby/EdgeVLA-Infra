# Task 10：按动作队列余量调度 Qwen

在 Ubuntu 按 10 Hz 消费真实 SmolVLA 动作，在同一台 DGX Spark 上执行 SmolVLA 和 Qwen2.5-VL-3B-Instruct。使用 Task 8 种子 0 的放碗动作前缀，先在 LIBERO 生成 160 步对应的固定输入。每轮 40 份双相机、8 维状态及指令（每 4 步刷新），16 张 768 像素斜前方相机图（每 10 步一次）。Qwen 判断上层抽屉开合。相同的序列化 payload 在各轮复用，[文件摘要](records/hashes.json)可用于核对输入。

三个条件共用一个预热后的双模型服务。off 只运行 SmolVLA，Qwen 权重仍驻留；immediate 在观察到期时提交；buffer 在至少剩 8 步动作且没有在途策略请求时提交。慢请求按采集顺序排队，同一时刻最多在途一个；两种监控模式各完成 48 次回答。队列使用项目 PrefixExecutor 的动作合并及取出逻辑。实验客户端直连 Spark 策略和控制端口，使用回放动作步作为计时基准，省略 ROS 桥和实时物理步进。固定补充请求间隔与正常 runner 的关节距离触发逻辑不同。

预热后以 off/immediate/buffer、immediate/buffer/off、buffer/off/immediate 三种顺序运行。每个条件 3 轮，共 120 个策略回复。RTT 从 Ubuntu 发送到收到匹配动作回复；启动等待为首个空控制 tick 到首个执行动作 tick，运行中耗尽等待单列。观察滞后为收到回答时已执行步数减去原采图步数，包含调度推迟。

| 条件 | 策略 RTT P50 / P95 / P99（ms） | 首步等待（三轮，ms） | 启动后耗尽总等待 | Qwen 滞后 P50 / P95（步） |
|---|---|---|---|---|
| off | 109.6 / 113.2 / 117.2 | 201 / 201 / 202 | 0 ms | — |
| immediate | 121.1 / 432.4 / 449.9 | 502 / 403 / 402 | 0 ms | 4 / 5 |
| buffer | 115.2 / 258.1 / 262.8 | 202 / 201 / 201 | 0 ms | 4 / 5 |

立即监控增加了 319.2 ms 的策略 P95；等待充足余量收回 174.3 ms，约占新增代价的 55%。三轮分别测得 immediate 的 P95 为 433、421、421 ms，buffer 为 251、261、256 ms。buffer 的发送推迟 P95 为 1 个动作步。本次三组均未发生启动后的动作耗尽。这里验证的是固定回放和单一阈值；P99 样本有限，未评估任务成功率或全局最优阈值。

## 复跑

从仓库根目录运行。Spark 使用策略环境，Ubuntu 使用 LIBERO 环境。两端用同一配置，自行选择可用端口。原始测量在 Spark 的首次真实策略调用前设置了 Torch 种子 0；下列常规服务入口使用环境默认的策略随机状态。动作值不参与回放观测的生成。

```bash
# Spark
PYTHONPATH=spark_inference:shared/edgevla_runtime python -m edgevla_client.main --config runs/task10/buffer_arbiter_r1/config.spark.yaml
```

```bash
# Ubuntu
d=runs/task10/buffer_arbiter_r1
work=$(mktemp -d)
mkdir "$work/proto"
protoc -Irobotlab_ws/protocol/proto --python_out="$work/proto" robotlab_ws/protocol/proto/control.proto
export PYTHONPATH="$work/proto:libero_ws:shared/edgevla_runtime"
MUJOCO_GL=egl python "$d/prepare.py" runs/task8/reverse_drawers_r1/placement_0.npz "$work/inputs"
python "$d/benchmark.py" "$d/config.spark.yaml" "$work/inputs" "$work/records"
```

[合并及分轮统计](summary.json) · [原始请求记录](records)
