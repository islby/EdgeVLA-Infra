import time
import numpy as np
import csv
import torch  # 必须导入 torch 用于同步
from edgevla_client.transport.ZmqPolicyServer import ZmqPolicyServer
from edgevla_client.policies.act_policy import ACTPolicyWrapper
from edgevla_client.transport.protocol_codec import DecodedObservation, ProtocolCodec
from edgevla_client.config.runtime_config import read_spark_config

def run_server(cfg, on_observation=None):
    settings = cfg.data["policy"]
    device = settings["device"]
    use_cuda = torch.device(device).type == "cuda"
    network = cfg.data["transport"]["spark"]
    inject_delay_ms = cfg.data["spark"]["inject_delay_ms"]
    flush_rows = cfg.data["metrics"]["spark_flush_rows"]
    csv_filename = cfg.metrics_path("spark")
    metrics_buffer = []

    if settings["name"] == "smolvla":
        from edgevla_client.policies.smolvla_policy import SmolVLAPolicyWrapper

        policy = SmolVLAPolicyWrapper(settings["checkpoint"], device, settings.get("n_action_steps"),
                                      cfg.data["robot"]["max_chunk_horizon"])
        policy.load()
    else:
        policy = ACTPolicyWrapper(settings["checkpoint"], device=device)
        if settings["backend"] == "tensorrt":
            from edgevla_client.benchmarking.trt_forward import ACTTensorRTForward

            print(f"Loading TensorRT engine: {cfg.engine_path}", flush=True)
            policy.load(forward_model=ACTTensorRTForward(cfg.engine_path, device))
        else:
            policy.load()
    codec = ProtocolCodec()

    def prepare(sample):
        inputs = codec.prepare_for_model(sample, device=device)
        if settings["name"] == "smolvla":
            inputs["task"] = sample.task_instruction
        return inputs

    if settings["warmup_count"]:
        camera = cfg.data["libero"]["camera"]
        shape = (camera["height"], camera["width"], 3)
        sample = DecodedObservation(
            observation_id=0, timestamp_ns=0, task_instruction="open the middle drawer of the cabinet",
            images={name: np.zeros(shape, dtype=np.uint8) for name in ("camera_main", "camera_wrist")},
            robot_state=np.zeros(8, dtype=np.float32),
        )
        for _ in range(settings["warmup_count"]):
            inputs = prepare(sample)
            policy.predict_action_chunk(inputs)
        if use_cuda:
            torch.cuda.synchronize(device)
        policy.reset()

    observer = None
    server_options = {"terminal_directory": csv_filename.parent / "terminal_events"}
    guarded = cfg.data["libero"].get("guard_bowl_and_middle", False)
    if guarded or cfg.data["libero"].get("qwen_observer", False):
        from edgevla_runtime.skills import DRAWERS
        from edgevla_client.agents.skill_planner import decode_rgb, select_skill
        from edgevla_client.agents.qwen_vl_agent import QwenVLAgent, STATE_QUESTION

        qwen = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3", device=device)
        qwen.load()
        print(f"Drawer observer loaded: {qwen.get_metadata()}", flush=True)
        vision_stream = torch.cuda.Stream(device=device) if use_cuda else None

        if guarded:
            import json

            def supervise(request):
                prompt = ("You supervise a robot skill. Telemetry comes from the simulator. FINISH if all "
                          "conditions in the goal are true. Otherwise CONTINUE while the step deadline has "
                          "not been reached. At or past the deadline, RETRY if a retry is available and "
                          "ABORT if none remains. Return exactly one word: CONTINUE, FINISH, RETRY, or ABORT.")
                answer, _ = qwen.answer_text(prompt + "\n" + json.dumps(request))
                return answer

            server_options["supervise"] = supervise

        if cfg.data["libero"].get("agent_goal"):
            if cfg.data["libero"].get("ordered_drawer_trial"):
                from edgevla_client.agents.skill_planner import DrawerPlan
                server_options["agent_handler"] = DrawerPlan(qwen)
            else:
                server_options["agent_handler"] = lambda request: select_skill(qwen, request)

        def observer(frame, skill_id=None):
            rgb = decode_rgb(frame)
            question = STATE_QUESTION if skill_id is None else STATE_QUESTION.replace("middle", DRAWERS[skill_id])
            label = "camera_main" if skill_id is None else "camera_agent"
            with torch.cuda.stream(vision_stream):
                raw, _ = qwen.answer_images(question, [(label, rgb)])
            return raw

        if use_cuda:
            torch.cuda.synchronize(device)  # Model weights are ready for the observer stream.

    # 初始化 CSV 表头
    with open(csv_filename, mode='w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            "obs_id", "policy_pipeline_ms", "simulated_total_ms", "cpu_recv_time",
            "dropped_observations",
        ])

    print(f"实验配置: 注入延迟 = {inject_delay_ms} ms | 数据将保存至: {csv_filename}")

    server = ZmqPolicyServer(
        bind_ip=network["bind_host"], port=network["port"], ready_port=network["ready_port"],
        policy_name=settings["name"], backend_name=settings["backend"],
        action_step_ns=cfg.action_step_ns, observer=observer, **server_options,
    )
    server.start()
    last_task = None

    try:
        while server.is_running:
            
            
            # 阻塞等待 C++ 发来新的 Observation
            client_id, payload, dropped_obs = (server.receive_latest_observation())
            t_recv = time.time() # 记录收到请求的真实时间
            
            obs = codec.decode_observation(payload)
            if obs is None:
                continue
            
            try:
                # ========================================================
                # 【2】推理与延迟注入
                # ========================================================
                # 开始计时 (纯粹测模型推理)
                t_start = time.perf_counter()
                
                if settings["name"] == "smolvla" and obs.task_instruction != last_task:
                    last_task = obs.task_instruction
                    print(f"SmolVLA task={last_task!r}", flush=True)
                model_inputs = prepare(obs)
                actions = policy.predict_action_chunk(model_inputs)
                
                # 强制等待 GPU 计算完成，否则测出来的只是 CPU 下发的耗时
                if use_cuda:
                    torch.cuda.current_stream(device).synchronize()
                    
                t_infer_end = time.perf_counter()
                policy_pipeline_ms = (t_infer_end - t_start) * 1000.0
                
                # 【核心】注入延迟（模拟网络抖动或模型变慢）
                if inject_delay_ms > 0:
                    time.sleep(inject_delay_ms / 1000.0)
                    
                simulated_total_ms = (time.perf_counter() - t_start) * 1000.0

                # ========================================================
                # 【3】数据存入内存缓冲（纯内存操作，耗时 < 0.01ms）
                # ========================================================
                metrics_buffer.append([
                    obs.observation_id,
                    round(policy_pipeline_ms, 2),
                    round(simulated_total_ms, 2),
                    round(t_recv, 4),
                    dropped_obs,
                ])
                
                # 缓冲区满了，批量落盘
                if len(metrics_buffer) >= flush_rows:
                    with open(csv_filename, mode='a', newline='') as f:
                        writer = csv.writer(f)
                        writer.writerows(metrics_buffer)
                    metrics_buffer.clear()

                # ========================================================
                # 【4】编码并回复
                # ========================================================
                reply_bytes = codec.encode_action_chunk(
                    observation_id=obs.observation_id,
                    actions=actions,
                    inference_ms=simulated_total_ms,
                    policy_name=settings["name"].upper(),
                    action_step_ns=cfg.action_step_ns,
                )
                server.send_action(client_id, reply_bytes)
                
                # 降低日志打印频率，避免终端 I/O 阻塞
                if obs.observation_id % 10 == 0:
                    print(f"\r✅ Obs_ID: {obs.observation_id} | policy pipeline: {policy_pipeline_ms:.1f}ms | 模拟总耗时: {simulated_total_ms:.1f}ms", end="", flush=True)

            except Exception as e:
                print(f"\n❌ 推理发生异常: {e}")
                continue

            # Capture only observations that produced a reply, outside inference timing.
            if on_observation is not None and on_observation(payload):
                break

    except KeyboardInterrupt:
        print("\n收到中断信号 (Ctrl+C)...")
    finally:
        # ========================================================
        # 【5】退出时，把缓冲里剩下的数据写完
        # ========================================================
        if metrics_buffer:
            with open(csv_filename, mode='a', newline='') as f:
                writer = csv.writer(f)
                writer.writerows(metrics_buffer)
            print(f"\n已将剩余的 {len(metrics_buffer)} 条数据落盘。")
            
        server.stop()
        print("Server 已关闭。")

def main():
    run_server(read_spark_config())


if __name__ == "__main__":
    main()