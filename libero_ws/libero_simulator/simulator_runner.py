import zmq
import time
import numpy as np
import cv2
import os
import argparse
import csv
from libero_simulator.environment import LiberoSimulator
from libero_simulator.observation import ObservationSerializer
from libero_simulator.proto.action_chunk_pb2 import ActionChunk


from libero_simulator.action_executor.act_executor import ACTExecutor
# from libero_simulator.action_executor.simple_executor import SimpleQueueExecutor

# 清理上次异常退出留下的僵尸 IPC 文件！
def clean_ipc_files():
    for f in ["/tmp/cpp_to_libero.ipc", "/tmp/libero_to_cpp.ipc"]:
        if os.path.exists(f):
            os.remove(f)

def get_executor(model_type="act", action_dim=7):
    """工厂函数：根据模型类型返回对应的执行器"""
    if model_type.lower() == "act":
        return ACTExecutor(action_dim=action_dim, k=0.01) 
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, default="act")
    parser.add_argument("--exp_name", type=str, default="baseline", help="实验名称(用于CSV命名)")
    parser.add_argument("--max_steps", type=int, default=500, help="单局最大步数限制 (防止死等)")
    parser.add_argument("--num_episodes", type=int, default=1, help="要跑的总局数")
    parser.add_argument("--no-gui", action="store_true", help="SSH 环境下禁用 OpenCV 弹窗")
    args = parser.parse_args()

    # 1. 启动前先大扫除
    clean_ipc_files()

    # 2. 实例化仿真器和执行器
    simulator = LiberoSimulator()
    obs_dict = simulator.reset(task_id=0)
    executor = get_executor(model_type=args.model_type, action_dim=7)
    
    # 3. 初始化 ZMQ
    context = zmq.Context()
    
    action_sub = context.socket(zmq.SUB)
    action_sub.connect("ipc:///tmp/cpp_to_libero.ipc")
    action_sub.setsockopt_string(zmq.SUBSCRIBE, "")
    
    obs_pub = context.socket(zmq.PUB)
    obs_pub.connect("ipc:///tmp/libero_to_cpp.ipc")

    # ========================================================
    # 初始化 CSV 记录
    # ========================================================
    csv_filename = f"metrics_libero_{args.exp_name}.csv"
    file_exists = os.path.isfile(csv_filename)
    csv_file = open(csv_filename, mode='a', newline='')
    csv_writer = csv.writer(csv_file)
    if not file_exists:
        csv_writer.writerow(["episode", "total_steps", "success", "final_reward", "wall_time"])
        csv_file.flush()

    print(f"🎮 LIBERO 实验启动 [{args.exp_name}] (模型: {args.model_type}) | 目标局数: {args.num_episodes} | 单局最大步数: {args.max_steps}")

    # 4. 循环状态变量初始化
    sim_dt = 0.1             # 10Hz 控制频率
    last_step_time = time.monotonic()
    obs_id = 0
    first_obs = True          # 启动时立刻发一次第一帧，点燃整个闭环
    episode_count = 0
    step_count = 0
    episode_start_time = time.time()
    try:
        while episode_count < args.num_episodes:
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
                    actions_2d = np.array(chunk.actions).reshape(chunk.horizon, chunk.action_dim)
                    executor.push_chunk(actions_2d) 
                    print(f"✅ [Ep {episode_count+1} | Step {step_count}] 采用最新 Chunk, ID: {chunk.header.message_id}")

                # ----------------------------------------------------
                # 步骤 2：获取并执行动作
                # ----------------------------------------------------
                action = executor.get_next_action()
                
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
                is_timeout = (step_count >= args.max_steps)
                
                if done or is_timeout:
                    success = 1 if reward >= 1.0 else 0
                    wall_time = time.time() - episode_start_time
                    
                    print(f"\n🏁 Episode {episode_count+1} 结束 | 步数: {step_count} | 超时: {is_timeout} | 成功: {bool(success)} | 耗时: {wall_time:.1f}s")
                    
                    # 记录数据
                    csv_writer.writerow([episode_count+1, step_count, success, reward, round(wall_time, 2)])
                    csv_file.flush()
                    
                    # 准备进入下一局
                    episode_count += 1
                    if episode_count >= args.num_episodes:
                        print(f"🎉 实验跑满 {args.num_episodes} 局，准备退出！")
                        break 
                        
                    obs_dict = simulator.reset(task_id=0)
                    executor.clear()
                    step_count = 0
                    episode_start_time = time.time()
                    
                    # 重置后发第一帧
                    if obs_dict:
                        obs_id += 1
                        obs_bytes = ObservationSerializer.serialize(obs_dict, obs_id, int(time.monotonic() * 1e9))
                        obs_pub.send(obs_bytes)
                    
                    continue # 跳过本次循环后续步骤，直接开始下一局
                
                # ----------------------------------------------------
                # 步骤 4：如果没结束，正常获取新图并发送
                # ----------------------------------------------------
                obs_dict = simulator.get_observation()
                
                if obs_dict and "image_main" in obs_dict:
                    img_bgr = cv2.cvtColor(obs_dict["image_main"], cv2.COLOR_RGB2BGR)
                    cv2.imshow("LIBERO", img_bgr)
                    cv2.waitKey(1)
                
                if obs_dict:
                    obs_id += 1
                    obs_bytes = ObservationSerializer.serialize(
                        obs_dict=obs_dict,
                        obs_id=obs_id,
                        timestamp_ns=int(time.monotonic() * 1e9)
                    )
                    obs_pub.send(obs_bytes)

            else:
                time.sleep(0.001)

    except KeyboardInterrupt:
        print("\n收到强制中断信号 (Ctrl+C)...")
    finally:
        csv_file.close()
        print(f"✅ 实验结束，数据已保存至 {csv_filename}")

if __name__ == "__main__":
    main()