import zmq
import time
import numpy as np
import cv2
import os
import argparse
import csv
from edgevla_runtime import load_runtime_config
from libero_simulator.environment import LiberoSimulator
from libero_simulator.observation import ObservationSerializer
from libero_simulator.proto.action_chunk_pb2 import ActionChunk


from libero_simulator.action_executor.act_executor import ACTExecutor
from libero_simulator.action_executor.prefix_executor import PrefixExecutor

def get_executor(model_type, action_dim, temporal_ensemble_k):
    """Build the executor with the configured temporal ensemble coefficient."""
    if model_type == "act":
        return ACTExecutor(action_dim=action_dim, k=temporal_ensemble_k)
    if model_type == "smolvla":
        return PrefixExecutor()
    raise ValueError(f"Unknown model type: {model_type}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to the shared runtime.yaml")
    parser.add_argument("--init-state-id", type=int, help="LIBERO initial state index for every episode")
    parser.add_argument("--seed", type=int, help="Random seed used at every environment reset")
    args = parser.parse_args()
    cfg = load_runtime_config(args.config)
    cfg.prepare_run("libero")
    settings = cfg.data["libero"]
    camera = settings["camera"]
    model_type = cfg.data["policy"]["name"]
    sequential = model_type == "smolvla"
    exp_name = cfg.data["experiment"]["name"]

    # The C++ bridge owns bind(); this client must not unlink live IPC sockets.
    simulator = LiberoSimulator(
        smolvla_observation=sequential,
        task_suite_name=settings["task_suite"], show_gui=False,
        camera_height=camera["height"], camera_width=camera["width"],
    )
    reset_kwargs = {
        "task_id": settings["task_id"],
        "init_state_id": settings.get("init_state_id") if args.init_state_id is None else args.init_state_id,
        "seed": settings.get("seed") if args.seed is None else args.seed,
    }
    print(f"LIBERO reset 参数: {reset_kwargs}")
    obs_dict = simulator.reset(**reset_kwargs)
    executor = get_executor(model_type, 7, settings["executor"]["temporal_ensemble_k"])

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

    def send_observation():
        payload = ObservationSerializer.serialize(
            obs_dict, obs_id, time.monotonic_ns(), task_instruction=simulator.task_instruction,
            jpeg_quality=camera["jpeg_quality"],
        )
        obs_pub.send(payload)

    retry_at = 0.0
    first_obs = True          # 启动时立刻发一次第一帧，点燃整个闭环
    episode_count = 0
    step_count = 0
    episode_start_time = time.time()
    try:
        while episode_count < settings['num_episodes']:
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
                latest_payload = None
                while True:
                    try:
                        latest_payload = action_sub.recv(zmq.NOBLOCK)
                    except zmq.Again:
                        break
                
                if latest_payload is not None:
                    chunk = ActionChunk()
                    chunk.ParseFromString(latest_payload)
                    if chunk.action_step_ns != cfg.action_step_ns:
                        raise ValueError("Action period differs from runtime.yaml; check Spark config")
                    if chunk.action_dim != 7 or not 0 < chunk.horizon <= cfg.data["robot"]["max_chunk_horizon"]:
                        raise ValueError("Invalid action chunk dimensions")
                    if sequential and chunk.header.message_id == 9999999:
                        # Reserved watchdog hold from traj_bridge. Drop any queued motion.
                        executor.clear()
                        continue
                    if not sequential or executor.accepts(chunk.header.message_id):
                        actions_2d = np.array(chunk.actions).reshape(chunk.horizon, chunk.action_dim)
                        executor.push_chunk(actions_2d)
                        print(f"✅ [Ep {episode_count+1} | Step {step_count}] 采用最新 Chunk, ID: {chunk.header.message_id}")

                # ----------------------------------------------------
                # 步骤 2：获取并执行动作
                # ----------------------------------------------------
                action = executor.get_next_action()
                if sequential and action is None:
                    if executor.pending_id is None:
                        obs_id += 1
                        executor.pending_id = obs_id
                        retry_at = current_time
                    if current_time >= retry_at:
                        send_observation()
                        retry_at = current_time + 1.0
                    continue
                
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

                # ========================================================
                # 【核心改造】判断本局是否结束 (任务完成 OR 步数超限)
                # ========================================================
                is_timeout = (step_count >= settings['max_steps'])
                
                if done or is_timeout:
                    success = 1 if reward >= 1.0 else 0
                    wall_time = time.time() - episode_start_time
                    
                    print(f"\n🏁 Episode {episode_count+1} 结束 | 步数: {step_count} | 超时: {is_timeout} | 成功: {bool(success)} | 耗时: {wall_time:.1f}s")
                    
                    # 记录数据
                    csv_writer.writerow([episode_count+1, step_count, success, reward, round(wall_time, 2)])
                    csv_file.flush()
                    
                    # 准备进入下一局
                    episode_count += 1
                    if episode_count >= settings['num_episodes']:
                        print(f"🎉 实验跑满 {settings['num_episodes']} 局，准备退出！")
                        break 
                        
                    obs_dict = simulator.reset(**reset_kwargs)
                    executor.clear()
                    step_count = 0
                    episode_start_time = time.time()
                    
                    # 重置后发第一帧
                    if obs_dict and not sequential:
                        obs_id += 1
                        send_observation()
                    
                    continue # 跳过本次循环后续步骤，直接开始下一局
                
                # ----------------------------------------------------
                # 步骤 4：如果没结束，正常获取新图并发送
                # ----------------------------------------------------
                obs_dict = simulator.get_observation()
                
                if settings["show_gui"] and obs_dict and "image_main" in obs_dict:
                    img_bgr = cv2.cvtColor(obs_dict["image_main"], cv2.COLOR_RGB2BGR)
                    cv2.imshow("LIBERO", img_bgr)
                    cv2.waitKey(1)
                
                if obs_dict and not sequential:
                    obs_id += 1
                    send_observation()

            else:
                time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n收到强制中断信号 (Ctrl+C)...")
    finally:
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
