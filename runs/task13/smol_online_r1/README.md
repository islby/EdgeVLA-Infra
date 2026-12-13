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
