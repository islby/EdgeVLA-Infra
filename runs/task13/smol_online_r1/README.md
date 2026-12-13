# Task 13 · SmolVLA 动作专家与 Qwen 派发时机的双机回归

在同一个常驻 Spark 服务上比较 PyTorch 原生前向（base）与 [Task 12 通过数值检查的单步专家](../../task12/smol_ablation_r1/README.md)（plain），分别配对立即派发（immediate）和补块返回后派发（idle）。每组使用 LIBERO goal 3 上层收碗任务、初态 0–9、seed 0、500 步预算。每个初态四组轮换顺序，Ubuntu 每局重启 ROS 桥和仿真，10 Hz 目标控制频率，Qwen 每 10 步监控一次。规划和监控都使用 Transformers Qwen2.5-VL-3B-Instruct。

两组均常驻 PyTorch 权重和一个 TRT 引擎，策略在同一非默认 CUDA 流运行。外层策略保持 smolvla/pytorch，实验服务只在首帧按文件选择内部专家，打印 ACTIVE base 或 ACTIVE plain，随后重置模型并固定 Torch 种子。启动时分别预热两条路径。READY 中的 pytorch 描述外层服务，不能用它判断本局内部专家。各局采样次数和未来观测会随闭环轨迹变化。

## 复现

使用本项目 Ubuntu ROS 2 Humble 与 libero 环境，Spark 使用 Task 12 的依赖、模型和实际构建的 plain.plan。脚本假定两端 JOB 为相同的绝对路径，Spark checkout 在 JOB/repo，plain.plan 在 JOB 下。先用新目录，避免混入旧 CSV。运行前检查 [配置生成器](configs.py) 中的地址、端口与 [启动脚本](paired.sh) 的环境路径。SSH 需支持非交互连接。

```bash
# Ubuntu 仓库根目录，spark 是 SSH 别名
JOB=/tmp/smol-study-r1
RUN=runs/task13/smol_online_r1
mkdir -p "$JOB"
python3 "$RUN/configs.py" "$JOB"
scp "$JOB/server.yaml" "spark:$JOB/server.yaml"
bash "$RUN/paired.sh" "$JOB" spark
scp -r "spark:$JOB/runs/server/terminal_events" "$JOB/"
python3 "$RUN/harvest.py" "$JOB"
python3 "$RUN/score.py"
```

[实验服务](serve.py) · [逐局核对](harvest.py) · [汇总程序](score.py)

## 40 局实测

总计 2917 条策略回复。下表按每组全部匹配的 ROS 回复汇总，含超时局。监控滞后计原计划至回复的控制步数，只有成功回答参与百分位计算。首动作等待另列在 summary.json。

| 专家 / 监控派发 | 策略回复 | RTT P50 / P95 / P99 ms | Qwen 回复 / 计划 | 计划至回复 P95 | 启动后耗尽等待 | 成功 |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch / 立即 | 701 | 115.81 / 310.11 / 346.07 | 284/284 | 5 步 | 0 ms | 7/10 |
| TRT / 立即 | 683 | 56.25 / 167.15 / 174.90 | 277/277 | 5 步 | 0 ms | 7/10 |
| PyTorch / 等补块 | 765 | 112.43 / 250.50 / 272.53 | 309/309 | 7 步 | 100.639 ms | 6/10 |
| TRT / 等补块 | 768 | 53.30 / 166.81 / 170.97 | 309/310 | 6 步 | 0 ms | 6/10 |

- **替换动作专家。** 同初态同调度下，立即和等补块两组均为 10/10 局 P95 更低，逐初态差值中位数分别为 −143.60 和 −83.17 ms。立即派发的合并 P99 降低 49.5%，等补块降低 37.3%。四组采图至回复 P95 均为 5 步。TRT 等补块在初态 4 的第 180 步观察被终态取代。
- **固定专家后端。** 等补块相对立即，PyTorch 的逐局 P95 在 10/10 局下降，中位差 −59.72 ms。TRT 仅 5/10 局下降，中位差 +0.42 ms。此次加速后，推迟监控的额外收益不稳定。四组均使用相同的非默认策略流。旧 Task 10 的绝对值来自另一轮服务，不能把旧降幅和本次降幅相乘。
- **控制结果。** 立即派发成功初态均为 0、1、2、3、4、7、8，等补块均为 0、1、2、3、4、7。初态 8 的差异跨两种后端出现。每格只有一局，不能推断成功率因果效应。同一局内的连续请求也不能当成独立任务。
- **空队列个案。** PyTorch 等补块组初态 5，第 470 步发出请求 114 时仅剩 1 步，RTT 108.586 ms。第 471 步收到时 overlap=0，该局仅一次耗尽等待。请求 113 虽然耗时 309.659 ms，却在剩 6 步时发出，回复仍有 2 步重叠。记录支持检查补块发起时的余量，单凭本组日志无法还原每个关节相似度判断。[控制日志](underflow_5_base_idle.txt)

[原始逐请求记录](records.json) · [合并与配对结果](summary.json)
