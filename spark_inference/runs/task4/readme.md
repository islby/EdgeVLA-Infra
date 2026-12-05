# Task 4 · ACT ONNX 导出与 TensorRT FP16 构建进度

**固定形状 ONNX 导出和 20 帧 FP32 数值验收通过。** 在 Task 2 的 20 条固定观测上，PyTorch 与 ONNX Runtime 输出的 14,000 个原始动作分量全部满足容差，最大绝对误差为 `1.2696e-5`。TensorRT FP16 engine 已构建并完成离线对照。原始单输出 engine 的动作出现大幅偏差；仅增加 `softmax_5` 输出后，20 帧的误差均下降。双输出 engine 已在线完成 LIBERO 任务；单输出精度修正、内存对照和 10 个固定起点的配对回归仍待完成。[逐帧报告](onnx_r1/parity_20frames.json)

## 验收条件

- 模型沿用 Task 2 的 `AmberHyunKIM/act_libero_goal_task0`，revision 为 `4db937e8de09123dd9b5707ab7704710000b5f25`。测试加载样本前按 manifest 校验文件名与 SHA256。[基线 manifest](../task2/benchmark_r1/manifest.json) · [测试 fixture](../../edgevla_client/test/test_act_export_wrapper.py)
- 每帧只做一次官方预处理，两个后端使用相同数值。主相机 `image_main` 和腕部相机 `image_wrist` 各为 `[1, 3, 256, 256]`，状态 `state` 为 `[1, 8]`。三路输入均为 FP32。比较位置是官方 postprocessor 之前的 `actions`，形状为 `[1, 100, 7]`。[Task 3 导出边界](../task3/readme.md)
- 参考路径为 Spark 上的 PyTorch CUDA，设置 `NVIDIA_TF32_OVERRIDE=0`；ONNX Runtime 使用 `CPUExecutionProvider`。20 帧复用同一个 ORT session，逐帧检查形状、类型、有限值，并以 PyTorch 为参考做逐元素比较，`atol=rtol=1e-4`。[验收代码](../../edgevla_client/test/test_act_onnx_parity.py)

## 实测误差

| 指标 | 20 帧结果 |
|---|---:|
| 通过帧数 | 20 / 20 |
| 超出容差的动作分量 | 0 / 14,000 |
| 全部动作分量的平均绝对误差 | 9.4211e-7 |
| 最坏单分量绝对误差 | 1.2696e-5 |
| 最大帧级相对 L2 误差 | 2.5101e-6 |

绝对误差和帧级相对 L2 误差均在 `frame_000131.npz` 取得最大值。由于每帧恰有 700 个动作分量，表中的总体平均绝对误差等于 20 个逐帧 `mean_abs` 的算术平均。最坏分量也低于绝对容差 `1e-4`。[逐帧明细](onnx_r1/parity_20frames.json)

**TF32 设置影响复现。** 首帧 `frame_000000.npz` 首次对照时，终端报告 445 / 700 个分量超出容差，最大绝对误差约为 `1.006e-3`。禁用 TF32 后，同一帧在原容差下通过，最大绝对误差降至 `4.0829e-6`。20 帧报告记录的是禁用 TF32 的实验。[精度设置与首帧结果](onnx_r1/parity_20frames.json)

## 复核结果与后续构建

导出器报告记录了图捕获、算子分解和 ONNX 翻译成功。报告中 `onnx.checker`、ORT 执行和精度验证前的灰色圆圈表示导出器跳过了自身的这些检查。单帧测试在导出后显式调用 checker 和 ORT，20 帧测试另存数值报告。[导出报告](onnx_r1/onnx_export_2026-12-01_19-22-58-337962_success.md) · [测试代码](../../edgevla_client/test/test_act_onnx_parity.py)

在 Spark 的 `spark_inference` 目录运行下列命令，可用**已有的** `runs/task4/onnx_r1/act_task0.onnx` 重做 20 帧验收。测试会更新同目录的 `parity_20frames.json`。

```bash
NVIDIA_TF32_OVERRIDE=0 python -m pytest -q -s \
  edgevla_client/test/test_act_onnx_parity.py::test_act_onnx_all_20_frames
```

当前仓库的 `onnx_r1/` 保存了导出报告和数值报告，ONNX 模型本体位于 Spark 实验环境。以下复现步骤使用这份已验收的图，FP16 的对照也沿用相同的 20 帧。

## 在 Spark 上构建 FP16 混合精度 engine

Spark 已确认使用 `/usr/bin/trtexec`，版本为 **11.5.0.63**。TensorRT 11 按图中声明的类型构建 engine，已移除旧版 `--fp16` 开关。这里用 ModelOpt AutoCast 从已验收的 FP32 图生成一份混合精度图，再由 `trtexec` 生成可加载的 plan。以下各段在 Spark 的 `spark_inference` 目录、同一个 Bash 终端中依次执行。[NVIDIA TensorRT 11.5 迁移指南](https://docs.nvidia.com/deeplearning/tensorrt/11.5.0/api/migration/tensorrt-10x-to-11x-trtexec.html)

### 1. 确认输入和输出目录

```bash
src=runs/task4/onnx_r1/act_task0.onnx
out=runs/task4/trt_fp16_r1
ls -lh "$src"
mkdir -p "$out"
set -o pipefail
```

记录输入图和它引用的外部权重文件的摘要，并从已序列化的图统计 ONNX 算子。若文件缺失，先在 Spark 找回通过 20 帧验收的那份导出。

```bash
python - "$src" <<'PY' | tee "$out/source_inventory.txt"
from collections import Counter
from pathlib import Path
import subprocess
import sys
import onnx

path = Path(sys.argv[1])
model = onnx.load(path, load_external_data=False)
files = {path}
for tensor in model.graph.initializer:
    for item in tensor.external_data:
        if item.key == "location":
            files.add(path.parent / item.value)
subprocess.run(["sha256sum", *sorted(files)], check=True)
for op, count in sorted(Counter(n.op_type for n in model.graph.node).items()):
    print(op, count)
PY
```

### 2. 确认转换工具

在已激活的 Python 环境中检查 AutoCast。如果提示 `No module named 'modelopt'`，先预览 ONNX 扩展会安装的依赖。

```bash
python -m pip install --dry-run 'nvidia-modelopt[onnx]'
```

确认依赖方案适合当前环境后安装。如果方案会替换已验收环境的关键包，可在独立转换环境中执行这一步，使用同一份 ONNX 文件。

```bash
python -m pip install 'nvidia-modelopt[onnx]'
python -m pip check
python -m modelopt.onnx.autocast --help
```

### 3. 转换并检查混合精度图

```bash
python -m modelopt.onnx.autocast \
  --onnx_path "$src" \
  --low_precision_type fp16 --keep_io_types --opset 18 --providers cpu \
  --output_path "$out/act_task0_fp16.onnx" \
  2>&1 | tee "$out/autocast.log"
```

此命令使用 AutoCast 默认生成的输入来选择精度。Task 2 的原始观测 NPZ 需要先经过官方预处理，才能作为 AutoCast 的模型输入。转换完成后，用下面的命令检查图和实际 I/O 类型，并核对两路图像、状态及动作的固定形状。后续运行 engine 时，应依据实际 I/O 类型绑定缓冲区。[ModelOpt AutoCast 命令行参数](https://github.com/NVIDIA/Model-Optimizer/blob/main/modelopt/onnx/autocast/__main__.py)

```bash
python - "$out/act_task0_fp16.onnx" <<'PY'
import sys
import onnx

onnx.checker.check_model(sys.argv[1])
graph = onnx.load(sys.argv[1], load_external_data=False).graph
for value in [*graph.input, *graph.output]:
    tensor = value.type.tensor_type
    print(value.name, onnx.TensorProto.DataType.Name(tensor.elem_type),
          [dim.dim_value for dim in tensor.shape.dim])
PY
```

预期名称与形状为 `image_main` 和 `image_wrist` 各 `[1,3,256,256]`、`state [1,8]`、`actions [1,100,7]`。

### 4. 在目标 Spark 构建并试加载

```bash
NVIDIA_TF32_OVERRIDE=0 /usr/bin/trtexec \
  --onnx="$out/act_task0_fp16.onnx" \
  --saveEngine="$out/act_task0_fp16_tf32off.plan" \
  --skipInference \
  2>&1 | tee "$out/build_tf32off.log"
```

图已固定 batch 和空间尺寸，构建命令直接读取图内形状。`--skipInference` 只执行构建。构建成功后另跑一次，确认该 Spark 能反序列化 engine 并执行推理。

```bash
NVIDIA_TF32_OVERRIDE=0 /usr/bin/trtexec \
  --loadEngine="$out/act_task0_fp16_tf32off.plan" \
  --warmUp=0 --duration=0 --iterations=1 \
  2>&1 | tee "$out/load_tf32off.log"
```

日志末尾的 `PASSED` 表示构建或试运行成功。动作精度使用下面的真实观测对照来判断。

## FP16 动作偏差排查记录

**定位结果。** 在这台 Spark 的 TensorRT 11.5.0.63 上，仅把 decoder 第 0 层交叉注意力的权重 `softmax_5` 增加为图输出并重建，20 帧相对 PyTorch FP32 的动作误差全部下降。目前能确认的是结果对这个输出边界敏感。具体是哪种融合、计算精度或 kernel 选择产生了差异，仍需单输出对照实验。[两种 engine 的逐帧结果](trt_fp16_debug/softmax_only_vs_torch_20frames.json)

### 1. 先解决加载失败，再复现动作偏差

首次构建时未设置 `NVIDIA_TF32_OVERRIDE`，`trtexec` 能加载 engine；Python 测试为对齐 PyTorch 参考值设置了 `NVIDIA_TF32_OVERRIDE=0`，Myelin 在创建 execution context 时报告构建和运行设置不一致。两端统一为 `0`，从同一份混合精度 ONNX 重建出 `act_task0_fp16_tf32off.plan`，随后可以执行真实样本推理。[初次加载日志](trt_fp16_r1/load.log) · [context 错误](trt_fp16_r1/context_failure.log) · [重建日志](trt_fp16_r1/build_tf32off.log)

重建后首帧动作形状正确、数值有限，但最大绝对误差达到 **0.874**。扩到 20 帧，14,000 个分量中有 **13,991** 个超出此前 FP32 的对照容差。最坏样本为 `frame_000030.npz`，其原始动作 `actions[0,60,3]` 从 PyTorch 的 **+1.61306** 变为 TRT 的 **−2.82031**。这里的索引分别指 batch、动作步和动作维度，比较位置在官方后处理之前。该测试将误差写入报告，pytest 通过仅确认执行、形状和有限值等断言通过。[单帧报告](trt_fp16_r1/trt_vs_torch_1frames.json) · [20 帧报告](trt_fp16_r1/trt_vs_torch_20frames.json) · [测试代码](../../edgevla_client/test/test_act_trt_parity.py)

### 2. 固定最坏帧，分开检查 ONNX 转换与 TRT 执行

对同样的预处理输入，Spark 单帧实测如下。最后一列比较完整的 700 个动作分量，各行标出参考路径。

| 执行路径 | `actions[0,60,3]` | 整帧相对 L2 误差 |
|---|---:|---|
| PyTorch FP32 | +1.61306226 | 参考 |
| ORT CPU，FP32 ONNX | +1.61306286 | 见 FP32 逐帧报告 |
| ORT CPU，混合精度 ONNX | +1.61035156 | 0.537%，对 ORT FP32 |
| TensorRT，FP32 engine | +1.61306298 | 0.000115%，对 PyTorch FP32 |
| TensorRT，原单输出 FP16 engine | −2.82031250 | 107.1%，对 PyTorch FP32 |

混合精度 ONNX 在 ORT CPU 上引入了一定误差，但没有复现这帧的符号翻转。同一套按名绑定输入、读取动作的代码在 FP32 engine 上也能对齐，整帧最大绝对误差为 `5.25e-6`。这使共用的相机映射、缓冲区绑定和原始 ONNX 导出成为较低优先级的原因。FP32 engine 和混合精度 ORT 的单帧对照数值取自 Spark 终端；仓库另有 FP32 engine 的构建记录。[FP32 构建日志](trt_fp32_control/build.log) · [FP32 ONNX 逐帧报告](onnx_r1/parity_20frames.json)

### 3. 按计算图增加探针，每轮先确认故障是否还在

每轮使用同一帧，把中间张量加为 ONNX 输出后重新构建 engine，再比较 ORT 和 TRT 的同名张量。新增输出可能改变构建结果，因此第一项始终检查最终动作。

| 调试图输出 | TRT 关键动作值 | 从这轮可以判断什么 |
|---|---:|---|
| 卷积、首个 Softmax、首尾 LayerNorm | −2.81836 | 故障仍在。首个 Softmax 的相对 L2 误差为 0.57%，最后一个 LayerNorm 已达 91.6%。大偏差在动作头之前已经形成。[粗定位](trt_fp16_debug/probes_frame_000030.json) |
| LayerNorm 的残差输入与输出 | −2.82031 | 故障仍在。`layer_norm_8` 误差为 0.049%，到 `add_116` 已达 86.9%，位于 `layer_norm_9` 之前。`add_116 = layer_norm_8 + view_196`，后一个加数来自 decoder 交叉注意力的输出投影。[残差对照](trt_fp16_debug/norm_probes_frame_000030.json) |
| 交叉注意力的 Q、K、分数、权重、V 和残差 | +1.61621 | 故障消失，整帧 TRT 对调试 ORT 的相对 L2 误差降至 0.515%。用该 engine 自己的中间张量复算 QK、Softmax、权重乘 V 和残差加法均接近。该轮无法直接揭示原 engine 内部哪一步出错。[交叉注意力对照](trt_fp16_debug/cross_attn_frame_000030.json) |
| 仅在 `actions` 外增加 `softmax_5` | +1.61230 | 调试 ORT 为 +1.61035，整帧 TRT 对调试 ORT 的相对 L2 误差降至 0.438%。在这次构建中，单独暴露这一路权重就足以改变结果。[单探针对照](trt_fp16_debug/softmax_only_frame_000030.json) |

`softmax_5` 是 decoder 交叉注意力的第六个 Softmax，输出形状为 `[8,100,130]`。每个注意力头的 100 个 query 分别对 130 个 key 分配权重。第一轮检查的是图里更早的 `softmax`，两者位置不同。

### 4. 用同一份 PyTorch FP32 参考复核全部 20 帧

| 指标 | 原始单输出 engine | 增加 `softmax_5` 的双输出 engine |
|---|---:|---:|
| 14,000 个动作分量的平均绝对误差 | 0.660781 | 0.001189 |
| 最大单分量绝对误差 | 4.43337（帧 000030） | 0.02007（帧 000100） |
| 最大帧级相对 L2 误差 | 109.24%（帧 000054） | 0.349%（帧 000108） |

20/20 帧的相对 L2 误差均下降，整体平均绝对误差约为原来的 **1/556**。在每帧旧 engine 的最坏位置，重新计算的 PyTorch 参考值与旧记录的最大差值为 **0**。这次比较只取 `actions` 评估精度；额外的 `softmax_5` 仍分配了输出缓冲区。[20 帧配对明细](trt_fp16_debug/softmax_only_vs_torch_20frames.json)

### 原因判断与未完成验证

- **最值得验证的解释**是暴露 `softmax_5` 改变了 decoder 交叉注意力附近可用的融合方式或 kernel 选择，进而改变了 FP16 中间值的计算、累加或写回方式。现有报告没有原始故障 engine 的内部权重值，也没有将偏差对应到一个确定的 TensorRT tactic。仅凭探针结果无法认定 Softmax 实现有错。
- **AutoCast 的精度损失**可能贡献剩余误差。日志报告 1199/1199 个节点被转换，部分过小的初始化值被替换为 `6.0e-08`。同一混合精度图在 ORT CPU 上的单帧误差较小，双输出 TRT engine 也在 20 帧上明显改善；目前没有证据把原来的大偏差单独归因于这些小权重。[转换日志](trt_fp16_r1/autocast.log)
## Spark 离线 benchmark 与最终动作对照

以下延迟来自同口径的两份 Spark benchmark manifest。[PyTorch 记录](benchmark_pytorch_tf32off_r1/manifest.json) · [TensorRT 记录](benchmark_trt_softmax_only_r1/manifest.json)

双输出 engine 为 `act_task0_fp16_softmax_only.plan`，每帧将 `actions` 交给官方后处理，`softmax_5` 的缓冲区留在 GPU。

两项单输出实验也已尝试。在原先最坏的帧 000030，仅将交叉注意力 Softmax 改为 FP32，动作块相对 L2 误差仍为 1.071。仅将权重乘 Value 的 MatMul 改为 FP32 时，默认构建级别和级别 0 均遇到 Myelin/NVRTC 编译失败，未取得该候选的数值结果。

两次计时固定相同 checkpoint、20 条样本、100 次预热和 1000 次测量，均设置 `NVIDIA_TF32_OVERRIDE=0`。`policy_pipeline_ms` 从已解码观测计到 CPU 最终动作，不含网络与观测解码。

| 分位数 | PyTorch FP32 | 双输出 TensorRT FP16 | 加速比 |
|---|---:|---:|---:|
| P50 | 19.132 ms | 2.964 ms | 6.45× |
| P95 | 20.207 ms | 3.573 ms | 5.66× |
| P99 | 20.747 ms | 3.791 ms | 5.47× |

官方 postprocessor 之后的 20 个动作块共 14,000 个分量。绝对误差均值为 0.000298，P99 为 0.001796，最大值为 0.008202。最坏样本为 `frame_000100.npz`，步索引 41、维度索引 2，PyTorch 与 TRT 的输出分别为 −0.228424 和 −0.236625。两种后端均已接入 Policy Server。上述误差来自固定观测的离线回放。[最终动作对照](trt_fp16_debug/final_actions_softmax_only_vs_torch_20frames.json)

## 在线运行与 TF32

在 Spark 的 `spark_inference` 目录运行：

```bash
NVIDIA_TF32_OVERRIDE=0 python -m edgevla_client.main --config ./edgevla_client/config/closed_loop_trt.yaml
```

这个前缀为本次 Python 进程禁用 NVIDIA 库在支持的 FP32 运算中使用 TF32 加速。混合精度 engine 仍按已构建的 FP16/FP32 图执行。当前用于对照的 engine 构建和运行均设置为 0；此前设置不一致时，Myelin 在创建 execution context 时直接报错。实际后端由所选文件中的 `policy.backend` 决定，启动后在 Spark 和 ROS 两端核对同一条 `READY session=… policy=act backend=…`。[NVIDIA cuBLAS 文档](https://docs.nvidia.com/cuda/cublas/index.html) · [上下文创建错误](trt_fp16_r1/context_failure.log)

## 闭环观察与原计划回归清单

实验中，默认随机 reset（初始状态和 seed 均为 null）时，PyTorch 和 TensorRT 都出现过成功局。最近一次 TensorRT 快照为任务 0、初始状态 1、seed 0；该目录 CSV 末尾记录了 227 步成功、随后第 2 至 5 局各 500 步失败。固定起点有助于配对，但各局的在线动作到达时序仍可能不同。CSV 跨实验追加，配置快照会更新，因此不能按整个目录计算按后端区分的成功率。[LIBERO 记录](../../../runs/closed_loop_trt_init00/libero.csv) · [配置快照](../../../runs/closed_loop_trt_init00/config.libero.yaml)

原计划的 “Run microbenchmark and closed-loop regression” 属于 Task 5 的运行时验收。当前进度如下：

| 项目 | 状态 | 比较口径 |
|---|---|---|
| 管线延迟 P50/P95/P99 | 已完成，可复用上表 | 两个后端各预热 100 次、测量 1000 次；6.45× 使用同轮禁用 TF32 的 PyTorch P50 作分母 |
| 在线内存 | 待补 | 分别单独启动两种实际服务，同一工具、相同预热与负载，记录预热后的驻留量、推理峰值及统计范围；Spark 使用统一内存，注明进程或系统口径 |
| 10 个固定初始状态 | 待补 | 同一任务取状态 0–9，每个状态用同一 seed、相同动作周期和 chunk 执行策略，各后端各跑一局，共 20 局；按后端和状态分目录，记录成功、步数、超时及丢弃情况 |

可以先推进 SmolVLA，把后两项保留为部署回归。若要按原计划关闭 ACT 回归验收，仍需补齐两项。即使两端都达到 10/10，也只能报告这组起点上成功数持平，再单独报告延迟和内存差异。
