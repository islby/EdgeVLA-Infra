import zmq
import time
import numpy as np
import cv2
import os
import argparse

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
        # ACT 用专门的时序集成执行器
        return ACTExecutor(action_dim=action_dim, k=0.01) 
    # elif model_type.lower() in ["smolvla", "octo", "rt1"]:
    #     # 其他大模型用简单覆盖执行器
    #     return SimpleQueueExecutor(action_dim=action_dim)
    else:
        raise ValueError(f"Unknown model type: {model_type}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", type=str, default="act")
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

    print(f"🎮 LIBERO 仿真服务已启动 (模型类型: {args.model_type})，等待 C++ 动作...")

    # 4. 循环状态变量初始化
    sim_dt = 0.05             # 20Hz 控制频率
    last_step_time = time.monotonic()
    obs_id = 0
    first_obs = True          # 启动时立刻发一次第一帧，点燃整个闭环

    while True:
        current_time = time.monotonic()
        
        # ========================================================
        # 固定频率执行物理仿真 (严格锁死 sim_dt 节拍)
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
                    # 不断取出，直到取空。latest_payload 会保留最后（最新）的一个
                    latest_payload = action_sub.recv(zmq.NOBLOCK)
                except zmq.Again:
                    break
            
            if latest_payload is not None:
                chunk = ActionChunk()
                chunk.ParseFromString(latest_payload)
                actions_2d = np.array(chunk.actions).reshape(chunk.horizon, chunk.action_dim)
                
                # 调用多态方法：ACT 会在内部做时序集成（平滑），其他模型直接覆盖
                executor.push_chunk(actions_2d) 
                print(f"✅ 采用最新 Chunk ({args.model_type}), ID: {chunk.header.message_id}")

            # ----------------------------------------------------
            # 步骤 2：获取下一步动作
            # ----------------------------------------------------
            action = executor.get_next_action()
            # 如果执行器内部实现了空队列保护，这里不需要额外判断；
            # 如果没有，这里可以加个保险：if action is None: action = np.zeros(7)

            # ----------------------------------------------------
            # 步骤 3：物理步进与异常重置逻辑
            # ----------------------------------------------------
            try:
                obs, reward, done, info = simulator.step(action)
            except ValueError as e:
                # 防止底层已经 terminated 却仍被 step
                if "executing action in terminated episode" in str(e):
                    print("⚠️ 捕获到底层已结束异常，强制重置环境...")
                    obs_dict = simulator.reset(task_id=0)
                    executor.clear()  # 重要：清空积压的旧动作
                    
                    # 不需要手动清空 ZMQ，因为下一次循环的"步骤1"会自动抽干
                    
                    if obs_dict:
                        obs_id += 1
                        obs_bytes = ObservationSerializer.serialize(
                            obs_dict=obs_dict,
                            obs_id=obs_id,
                            timestamp_ns=int(time.monotonic() * 1e9)
                        )
                        obs_pub.send(obs_bytes)
                    
                    continue # 跳过本次循环的剩余部分，直接开始下一个节拍
                else:
                    raise e # 其他未预期的异常直接抛出

            if done:
                print("🏁 任务结束，自动重置 LIBERO 环境...")
                obs_dict = simulator.reset(task_id=0) 
                executor.clear()
            else:
                obs_dict = simulator.get_observation()
            
            # ----------------------------------------------------
            # 步骤 4：可视化与发送观测给 C++
            # ----------------------------------------------------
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
            # ----------------------------------------------------
            # 没到 50ms 的空闲时间，让出 CPU，防止死循环占满核心
            # ----------------------------------------------------
            time.sleep(0.001)

if __name__ == "__main__":
    main()