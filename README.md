# Embodied-AI-Infra-Journey · ACT TensorRT 推理优化

在 Ubuntu 上运行 LIBERO 仿真与 ROS 2 桥接，在 NVIDIA DGX Spark 上运行策略推理，构成双机控制闭环。

> 当前分支 `add/ACT_tensorRT_Backend` 保留了这一阶段的实验实现。[返回 main 查看最新架构与实验结果](https://github.com/islby/Embodied-AI-Infra-Journey/tree/main)

## 推理加速与动作精度

将 ACT 从 PyTorch 部署到 TensorRT 时，如何确认提速后输出的动作仍然可用？

先用 ONNX Runtime 对照 PyTorch，再检查 FP16 引擎的中间张量。原始引擎在部分帧出现大幅偏差。将交叉注意力的 `softmax_5` 作为第二个输出后，20 帧的误差均下降，14,000 个最终动作分量的最大绝对误差为 **0.008202**。具体是哪项图优化造成差异，仍待验证。

## 离线配对结果

| 推理后端 | 管线 P50 | 相对加速 |
|---|---:|---:|
| PyTorch FP32 | 19.132 ms | 1.00× |
| TensorRT FP16 双输出 | 2.964 ms | **6.45×** |

两组使用相同的 20 帧观测和前后处理，关闭 TF32，各预热 100 次、测量 1000 次。计时从已解码观测开始，到 CPU 得到动作为止，不含网络传输。

## 快速复现

1. 在 Spark 上按[构建与精度检查](spark_inference/runs/task4/readme.md)验证引擎，复跑同轮配对测试。需要重新采样时见 [ACT 回放与采样](spark_inference/runs/task2/benchmark.md)。
2. 两机使用 [TensorRT 配置](config/closed_loop_trt.yaml)，按[运行手册](docs/runbook.md)启动策略服务、ROS 桥和 LIBERO。
