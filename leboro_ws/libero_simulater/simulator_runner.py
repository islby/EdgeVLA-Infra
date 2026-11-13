import zmq
import time
import numpy as np
from environment import LiberoSimulator
from observation import ObservationSerializer
from action_executor import ActionExecutor
from libero_simulater.proto.action_chunk_pb2 import ActionChunk

def main():
    simulator = LiberoSimulator()
    simulator.reset(task_id=0)
    executor = ActionExecutor(action_dim=7)
    
    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind("tcp://*:6666")
    print("🎮 LIBERO 仿真服务已启动，等待动作...")

    # 物理引擎控制频率 (例如 20Hz)
    sim_dt = 0.05 
    last_step_time = time.time()

    while True:
        # 1. 检查有没有收到 C++ 发来的新 Chunk
        # 使用 NOBLOCK，不阻塞物理引擎的步进
        try:
            payload = socket.recv(zmq.NOBLOCK)
            chunk = ActionChunk()
            chunk.ParseFromString(payload)
            
            # 把收到的 1D 数组还原成 (horizon, 7) 的 2D 矩阵
            actions_2d = np.array(chunk.actions).reshape(chunk.horizon, chunk.action_dim)
            executor.push_chunk(actions_2d)
            
            # 注意：ZMQ 是 REP 模式，收到消息必须回一次。
            # 由于你每次只处理一帧，这里先回个简单的 ACK 或当前状态
            socket.send(b"ACK") 
            
        except zmq.Again:
            # 没收到消息，继续往下走
            pass

        # 2. 按照固定频率执行物理仿真
        current_time = time.time()
        if current_time - last_step_time >= sim_dt:
            # 从队列拿动作
            action = executor.get_next_action()
            
            # 推演仿真
            simulator.step(action)
            
            # 获取新观测并发送 (或者等 C++ 主动请求)
            # ... 渲染和发送逻辑 ...
            
            last_step_time = current_time

if __name__ == "__main__":
    main()