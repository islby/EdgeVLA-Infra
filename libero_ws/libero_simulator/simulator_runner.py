import zmq
import time
import numpy as np
import cv2
import os
import argparse
import csv
import json
from libero_simulator.completion_guard import review
from pathlib import Path
from tempfile import mkdtemp
from edgevla_runtime import load_runtime_config
from libero_simulator.drawer_observer import DrawerObserver
from libero_simulator.agent_capture import AgentCapture
from libero_simulator.terminal_feedback import TerminalOutbox
from edgevla_runtime.skills import DRAWERS
from libero_simulator.agent_client import AgentAborted, AgentClient, SKILLS
from libero_simulator.proto.observation_pb2 import RobotObservation
from libero_simulator.async_metrics import AsyncEpisodeMetrics
from libero_simulator.environment import LiberoSimulator
from libero_simulator.observation import ObservationSerializer
from libero_simulator.proto.action_chunk_pb2 import ActionChunk


from libero_simulator.action_executor.act_executor import ACTExecutor
from libero_simulator.action_executor.prefix_executor import PrefixExecutor

def get_executor(model_type, action_dim, settings):
    if model_type == "act":
        return ACTExecutor(action_dim=action_dim, k=settings["temporal_ensemble_k"])
    if model_type == "smolvla":
        return PrefixExecutor(settings["refill_fraction"], settings["joint_distance_threshold"])
    raise ValueError(f"Unknown model type: {model_type}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the shared runtime.yaml")
    parser.add_argument("--init-state-id", type=int, help="LIBERO initial state index for every episode")
    parser.add_argument("--seed", type=int, help="Random seed used at every environment reset")
    parser.add_argument("--rule-agent", action=argparse.BooleanOptionalAction, default=None, help="Wait for a rule Agent START before each SmolVLA episode")
    parser.add_argument("--agent-timeout-s", type=float)
    parser.add_argument("--agent-capture-every", type=int, metavar="STEPS",
                        help="Save camera_agent locally before motion, every N steps and at episode end")
    args = parser.parse_args()
    overrides = {key: value for key, value in vars(args).items() if key != "config" and value is not None}
    cfg = load_runtime_config(args.config, libero_overrides=overrides)
    cfg.prepare_run("libero")
    settings = cfg.data["libero"]
    camera = settings["camera"]
    model_type = cfg.data["policy"]["name"]
    is_smolvla = model_type == "smolvla"
    capture_every = settings.get("agent_capture_every")
    exp_name = cfg.data["experiment"]["name"]

    # The C++ bridge owns bind(); this client must not unlink live IPC sockets.
    simulator = LiberoSimulator(
        smolvla_observation=is_smolvla, agent_camera=capture_every is not None,
        task_suite_name=settings["task_suite"], show_gui=False,
        camera_height=camera["height"], camera_width=camera["width"],
    )
    reset_kwargs = {
        "task_id": settings["task_id"],
        "preopened_bowl_test": settings.get("preopened_bowl_test", False),
        "init_state_id": settings.get("init_state_id"),
        "seed": settings.get("seed"),
    }
    print(f"LIBERO reset 参数: {reset_kwargs}")
    obs_dict = simulator.reset(**reset_kwargs)
    executor = get_executor(model_type, 7, settings["executor"])

    # 3. 初始化 ZMQ
    context = zmq.Context()
    
    action_sub = context.socket(zmq.SUB)
    action_sub.connect(cfg.data["transport"]["ipc"]["actions"])
    action_sub.setsockopt_string(zmq.SUBSCRIBE, "")
    
    obs_pub = context.socket(zmq.PUB)
    obs_pub.connect(cfg.data["transport"]["ipc"]["observations"])

    # ========================================================
    # 初始化 CSV 记录
    # ========================================================
    csv_filename = cfg.metrics_path("libero")
    file_exists = os.path.isfile(csv_filename)
    csv_file = open(csv_filename, mode='a', newline='')
    csv_writer = csv.writer(csv_file)
    if not file_exists:
        csv_writer.writerow(["episode", "total_steps", "success", "final_reward", "wall_time"])
        csv_file.flush()

    print(f"🎮 LIBERO 实验启动 [{exp_name}] (模型: {model_type}) | 目标局数: {settings['num_episodes']} | 单局最大步数: {settings['max_steps']}")

    # 4. 循环状态变量初始化
    sim_dt = cfg.action_step_ns / 1e9  # Wall-clock pacing; not the physics timestep
    last_step_time = time.monotonic()
    obs_id = 0

    agent = None
    skill_id = None
    ordered = settings.get("ordered_drawer_trial", False)
    completed_skill = ""
    goal = settings.get("agent_goal")
    if goal or settings.get("rule_agent", False):
        spark = cfg.data["transport"]["spark"]
        agent = AgentClient(context, f"tcp://{spark['host']}:{spark['ready_port']}", settings.get("agent_timeout_s", 5.0))

    def record_decision(command, selected_skill, reason):
        with (csv_filename.parent / "agent_decisions.csv").open("a", newline="") as stream:
            writer = csv.writer(stream)
            if stream.tell() == 0:
                writer.writerow(["episode", "request_id", "goal", "command", "skill_id", "reason", "instruction"])
            writer.writerow([episode_count + 1, agent.request_id, goal or simulator.task_instruction,
                             command, selected_skill, reason, SKILLS.get(selected_skill, "")])

    def encode_observation():
        return ObservationSerializer.serialize(
            obs_dict, obs_id, time.monotonic_ns(), task_instruction=SKILLS[skill_id] if skill_id else simulator.task_instruction,
            jpeg_quality=camera["jpeg_quality"],
        )

    pending_payload = None
    retry_at = 0.0
    first_obs = True          # 启动时立刻发一次第一帧，点燃整个闭环
    episode_count = 0
    metrics = AsyncEpisodeMetrics(1) if is_smolvla else None
    step_count = 0
    episode_start_time = time.time()
    placement = None
    observer = None
    capture = None
    outbox = None

    def queue_terminal(outcome, image=""):
        if outbox is not None:
            if observer is not None:
                observer.discard_deferred("superseded_by_terminal")
            outbox.enqueue(episode_count + 1, step_count, outcome, image)

    def deliver_terminal():
        if outbox is not None:
            if observer is not None:
                observer.drain(episode_count + 1, step_count)
            outbox.flush()

    try:
        spark = cfg.data["transport"]["spark"]
        endpoint = f"tcp://{spark['host']}:{spark['ready_port']}"
        if agent is not None or settings.get("qwen_observer", False):
            outbox = TerminalOutbox(context, endpoint, csv_filename.parent / "terminal_outbox",
                                    settings.get("agent_timeout_s", 5.0))
            outbox.flush()
        if capture_every:
            capture = AgentCapture(csv_filename.parent, capture_every)
            if settings.get("qwen_observer", False):
                observer = DrawerObserver(context, endpoint, capture.directory, settings.get("agent_timeout_s", 5.0),
                                          min_actions=settings.get("qwen_min_actions", 0),
                                          defer_during_refill=settings.get("qwen_defer_during_refill"))
                capture.observer = observer
            print(f"camera_agent capture: {capture.directory}", flush=True)
            if not goal:
                capture.record(simulator, 1, 0)
        if settings.get("preopened_bowl_test"):
            from libero_simulator.drawer_placement import PlacementTrace
            directory = capture.directory if capture else Path(mkdtemp(prefix="placement_", dir=csv_filename.parent))
            placement = PlacementTrace(directory)
            placement.record(simulator.env, 1, 0)
        while episode_count < settings['num_episodes']:
            if observer is not None:
                observer.poll(episode_count + 1, step_count)
            current_time = time.monotonic()
            
            # ========================================================
            # 固定频率执行物理仿真
            # ========================================================
            if (current_time - last_step_time >= sim_dt) or first_obs:
                first_obs = False
                last_step_time = current_time  
                
                # ----------------------------------------------------
                # 步骤 1：抽干 ZMQ 缓存，只保留最新动作
                # ----------------------------------------------------
                chunk = None
                watchdog_hold = False
                while True:
                    try:
                        payload = action_sub.recv(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    candidate = ActionChunk.FromString(payload)
                    if is_smolvla and candidate.header.message_id == 9999999:
                        watchdog_hold = True
                    elif not is_smolvla or executor.accepts(candidate.header.message_id):
                        chunk = candidate

                if watchdog_hold:
                    metrics.record_empty_tick(current_time)
                    executor.clear()
                    pending_payload = None
                    continue

                if chunk is not None:
                    if chunk.action_step_ns != cfg.action_step_ns:
                        raise ValueError("Action period differs from runtime.yaml; check Spark config")
                    if chunk.action_dim != 7 or not 0 < chunk.horizon <= cfg.data["robot"]["max_chunk_horizon"]:
                        raise ValueError("Invalid action chunk dimensions")
                    actions = np.asarray(chunk.actions).reshape(chunk.horizon, chunk.action_dim)
                    if is_smolvla:
                        elapsed, overlap = executor.merge_reply(actions, step_count)
                        metrics.record_reply(chunk.header.message_id, step_count, elapsed, overlap)
                        pending_payload = None
                        print(f"[Ep {episode_count+1} | Step {step_count}] reply={chunk.header.message_id} "
                              f"elapsed_steps={elapsed} overlap={overlap} remaining={len(executor.actions)}")
                    else:
                        executor.push_chunk(actions)
                        print(f"✅ [Ep {episode_count+1} | Step {step_count}] 采用最新 Chunk, ID: {chunk.header.message_id}")

                if agent is not None and skill_id is None:
                    if agent.deadline is None:
                        observation = RobotObservation.FromString(encode_observation())
                        if goal:
                            observation.task_instruction = goal
                        agent.request_start(episode_count + 1, observation, cfg.action_step_ns, completed_skill=completed_skill)
                        print(f"[Agent] waiting for START request={agent.request_id}", flush=True)
                    try:
                        skill_id = agent.poll_start()
                    except AgentAborted as exc:
                        queue_terminal("terminated")
                        record_decision("ABORT", "", str(exc))
                        print(f"[Agent] ABORT goal={goal!r} reason={exc}", flush=True)
                        csv_writer.writerow([episode_count + 1, step_count, 0, 0.0, round(time.time() - episode_start_time, 2)])
                        if metrics is not None:
                            metrics.save(csv_filename.parent, step_count, "agent_aborted", current_time)
                        deliver_terminal()
                        break
                    except TimeoutError:
                        queue_terminal("timeout")
                        deliver_terminal()
                        raise
                    if skill_id is None:
                        continue
                    if ordered:
                        expected = "open_top_drawer_and_put_bowl_inside" if completed_skill else "open_middle_drawer"
                        if skill_id != expected:
                            raise ValueError(f"Unexpected START {skill_id}, expected {expected}")
                    record_decision("START", skill_id, agent.reason)
                    if goal:
                        simulator.observed_drawer = DRAWERS[skill_id]
                        observer.start_skill(skill_id, capture_every)
                        if step_count == 0:
                            capture.record(simulator, episode_count + 1, 0)
                        print(f"[Agent] goal={goal!r} reason={agent.reason!r} instruction={SKILLS[skill_id]!r}", flush=True)
                    print(f"[Agent] START request={agent.request_id} skill={skill_id}", flush=True)

                if is_smolvla:
                    joints = obs_dict["joint_positions"]
                    if executor.needs_observation(joints):
                        obs_id += 1
                        executor.begin_request(obs_id, step_count, joints)
                        pending_payload = encode_observation()
                        retry_at = current_time
                        print(f"[Ep {episode_count+1} | Step {step_count}] request={obs_id} "
                              f"remaining={len(executor.actions)}")
                    if pending_payload is not None and current_time >= retry_at:
                        # Retry the original observation with the original step anchor.
                        obs_pub.send(pending_payload)
                        retry_at = current_time + 1.0

                if observer is not None:
                    observer.dispatch(step_count, len(executor.actions), executor.pending_id is not None)
                action = executor.get_next_action()
                if action is None:
                    metrics.record_empty_tick(current_time)
                    continue
                if metrics is not None:
                    metrics.record_action_tick(current_time)

                try:
                    obs, reward, done, info = simulator.step(action)
                except ValueError as e:
                    if "executing action in terminated episode" in str(e):
                        print("⚠️ 捕获到底层已结束异常，强制重置环境...")
                        done = True
                        reward = 0.0
                    else:
                        raise e
                
                step_count += 1
                if placement is not None:
                    placement.record(simulator.env, episode_count + 1, step_count)

                # ========================================================
                # 【核心改造】判断本局是否结束 (任务完成 OR 步数超限)
                # ========================================================
                is_timeout = (step_count >= settings['max_steps'])
                
                if settings.get("guard_bowl_and_middle"):
                    predicates = dict(middle_drawer_open=bool(simulator.env.env._eval_predicate(
                        ["open", "wooden_cabinet_1_middle_region"])), bowl_inside_top_drawer=bool(simulator.env.check_success()))
                    done = all(predicates.values())
                    reward = float(done)
                    if done or is_timeout:
                        result = review(context, cfg.data["transport"]["spark"], settings.get("agent_timeout_s", 5),
                                        episode_count + 1, step_count, settings["max_steps"], predicates)
                        done = True
                        reward = float(result["decision"] == "FINISH")
                        with (csv_filename.parent / "completion_guard.jsonl").open("a") as stream:
                            stream.write(json.dumps(result) + "\n")
                        print(f"[Agent] proposal={result['proposal']} decision={result['decision']} "
                              f"missing={result['missing']}", flush=True)
                terminal = None
                if done or is_timeout:
                    success = int(reward >= 1.0 and (not ordered or bool(completed_skill)))
                    terminal = "success" if success else ("timeout" if is_timeout else "terminated")
                final_image = ""
                if capture is not None:
                    name = capture.record(simulator, episode_count + 1, step_count, terminal)
                    if terminal:
                        final_image = f"{capture.directory.name}/{name}"
                if done or is_timeout:
                    queue_terminal(terminal, final_image)
                    wall_time = time.time() - episode_start_time
                    
                    print(f"\n🏁 Episode {episode_count+1} 结束 | 步数: {step_count} | 超时: {is_timeout} | 成功: {bool(success)} | 耗时: {wall_time:.1f}s")
                    
                    # 记录数据
                    csv_writer.writerow([episode_count+1, step_count, success, reward, round(wall_time, 2)])
                    csv_file.flush()
                    if metrics is not None:
                        metrics.save(csv_filename.parent, step_count, "finished", current_time)
                        metrics = None
                    
                    deliver_terminal()
                    # 准备进入下一局
                    episode_count += 1
                    if episode_count >= settings['num_episodes']:
                        print(f"🎉 实验跑满 {settings['num_episodes']} 局，准备退出！")
                        break 
                        
                    skill_id = None
                    completed_skill = ""
                    obs_dict = simulator.reset(**reset_kwargs)
                    if placement is not None:
                        placement.record(simulator.env, episode_count + 1, 0)
                    if capture is not None and not goal:
                        capture.record(simulator, episode_count + 1, 0)
                    executor.clear()
                    pending_payload = None
                    step_count = 0
                    if is_smolvla:
                        metrics = AsyncEpisodeMetrics(episode_count + 1)
                    episode_start_time = time.time()
                    
                    # 重置后发第一帧
                    if obs_dict and not is_smolvla:
                        obs_id += 1
                        obs_pub.send(encode_observation())
                    
                    continue # 跳过本次循环后续步骤，直接开始下一局
                
                # ----------------------------------------------------
                # 步骤 4：如果没结束，正常获取新图并发送
                # ----------------------------------------------------
                obs_dict = simulator.get_observation()
                if (ordered and skill_id == "open_middle_drawer" and
                        simulator.env.env._eval_predicate(["open", "wooden_cabinet_1_middle_region"])):
                    record_decision("SUCCESS", skill_id, f"LIBERO open predicate at step {step_count}")
                    print(f"[Agent] SUCCESS step={step_count} skill={skill_id}", flush=True)
                    completed_skill, skill_id = skill_id, None
                    executor.clear()
                    pending_payload = None
                    continue
                
                if settings["show_gui"] and obs_dict and "image_main" in obs_dict:
                    img_bgr = cv2.cvtColor(obs_dict["image_main"], cv2.COLOR_RGB2BGR)
                    cv2.imshow("LIBERO", img_bgr)
                    cv2.waitKey(1)
                
                if obs_dict and not is_smolvla:
                    obs_id += 1
                    obs_pub.send(encode_observation())

            else:
                time.sleep(0.001)

    except KeyboardInterrupt:
        if metrics is not None:
            metrics.save(csv_filename.parent, step_count, "interrupted", time.monotonic())
        print("\n收到强制中断信号 (Ctrl+C)...")
    finally:
        if placement is not None:
            placement.close()
        if observer is not None:
            observer.close(min(episode_count + 1, settings["num_episodes"]), step_count)
        if agent is not None:
            agent.close()
        csv_file.close()
        action_sub.close(linger=0)
        obs_pub.close(linger=0)
        context.term()
        if simulator.env is not None:
            simulator.env.close()
        if settings["show_gui"]:
            cv2.destroyAllWindows()
        print(f"✅ 实验结束，数据已保存至 {csv_filename}")

if __name__ == "__main__":
    main()
