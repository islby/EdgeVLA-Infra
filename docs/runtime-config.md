# Ubuntu 与 Spark 共用运行配置

编辑仓库根目录的 `config/runtime.yaml`。两台机器分别部署同一份 YAML 和 `shared/edgevla_runtime` 包，并在自己的文件系统中记录 metrics。启动时比较日志中的 SHA-256 即可核对配置。相对输出路径从 YAML 的真实路径解析，默认是 `runs/baseline/{robot,libero,spark}.csv`。每次独立实验使用新的 `experiment.name`，避免把多轮结果写入同一个目录。

## Ubuntu 启动

从仓库根目录运行。colcon 构建 panda_mock 时会一起安装共享 Python 配置模块。

```bash
source /opt/ros/humble/setup.bash
(cd robotlab_ws && colcon build --symlink-install --packages-select panda_mock)
source robotlab_ws/install/setup.bash
ros2 launch panda_mock bringup.launch.py config:="$PWD/config/runtime.yaml"
```

在另一个终端激活已有 LIBERO 环境，从仓库根目录运行以下命令。原来的轮数、步数、GUI 等命令行参数现在从 YAML 读取。

```bash
python -m pip install -e ./shared/edgevla_runtime -e ./libero_ws
python -m libero_simulator.simulator_runner --config "$PWD/config/runtime.yaml"
```

`timing.action_hz` 控制 LIBERO 主循环的墙钟节奏，也决定动作消息里的 `action_step_ns`。C++ 会拒绝周期不匹配的动作。仿真内部的物理步长、checkpoint 训练时的动作频率和 ros2_control 的 100 Hz 属于独立设置。跨机联调时先保留 10 Hz，直到 Spark 编码器也接入配置。

## Spark 的 runtime_config.py

将同版本的配置和共享包放到 Spark，在推理环境执行 `python -m pip install -e ./shared/edgevla_runtime`。下面可以作为 Spark 上的 `edgevla_client/runtime/runtime_config.py` 全文。

```python
import argparse
from edgevla_runtime import RuntimeConfig, load_runtime_config


def read_spark_config() -> RuntimeConfig:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_runtime_config(parser.parse_args().config)
    cfg.prepare_run("spark")
    return cfg
```

在 Spark 主入口的 `main()` 中导入并调用它，替换当前环境变量、模型构造和 CSV 文件名。

```python
from edgevla_client.runtime.runtime_config import read_spark_config

cfg = read_spark_config()
p = cfg.data["policy"]
net = cfg.data["transport"]["spark"]
inject_delay_ms = cfg.data["spark"]["inject_delay_ms"]
csv_filename = cfg.metrics_path("spark")
BUFFER_SIZE = cfg.data["metrics"]["spark_flush_rows"]

# loader 已验证当前支持的组合为 act / pytorch。
policy = ACTPolicyWrapper(p["checkpoint"], device=p["device"])
policy.load()
codec = ProtocolCodec()
```

把 `ACTPolicyWrapper.load()` 的异常重新抛出（在现有 except 中加 `raise`），确保模型或 processor 加载失败时停止启动。可在创建 ZMQ server 前运行以下预热，输入结构与当前 ACT-LIBERO 路径一致。预热调用不会发送动作、注入延迟或进入正式 CSV。

```python
import numpy as np
from edgevla_client.transport.protocol_codec import DecodedObservation

if p["warmup_count"]:
    camera = cfg.data["libero"]["camera"]
    shape = (camera["height"], camera["width"], 3)
    sample = DecodedObservation(0, 0, "", [np.zeros(shape, np.uint8) for _ in range(2)],
                                np.zeros(8, np.float32))
    for _ in range(p["warmup_count"]):
        inputs = codec.prepare_for_model(sample, device=p["device"])
        policy.predict_action_chunk(inputs)
    if torch.device(p["device"]).type == "cuda":
        torch.cuda.synchronize(p["device"])
    policy.reset()

server = ZmqPolicyServer(bind_ip=net["bind_host"], port=net["port"])
server.start()
```

正式推理同样使用 `codec.prepare_for_model(obs, device=p["device"])`，GPU 同步使用配置的 device。将编码器 `ProtocolCodec.encode_action_chunk` 的参数表末尾加上必填关键字参数 `*, action_step_ns: int`，并把函数内固定的 100000000 改为 `chunk.action_step_ns = action_step_ns`。调用处写成以下形式，测试和其他调用方也要传入周期。

```python
reply_bytes = codec.encode_action_chunk(
    observation_id=obs.observation_id,
    actions=actions,
    policy_name=p["name"].upper(),
    inference_ms=simulated_total_ms,
    action_step_ns=cfg.action_step_ns,
)
```

Spark 完成上述接入并安装现有推理包后，从仓库根目录启动。

```bash
python -m edgevla_client.main --config "$PWD/config/runtime.yaml"
```

当前 loader 只接受已有实现的 PyTorch ACT。要启用 TensorRT，需要先实现推理后端和相应模型加载，再扩展 loader 的支持范围。
