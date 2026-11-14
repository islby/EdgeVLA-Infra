import zmq
import time
import numpy as np

# 导入编译出来的 protobuf 模块
import edgevla_client.transport.common_pb2 as common_pb2
import edgevla_client.transport.observation_pb2 as observation_pb2
import edgevla_client.transport.action_chunk_pb2 as action_chunk_pb2

def run_server():
    context = zmq.Context()
    # ROUTER 模式：服务端专用，可以区分不同客户端的身份
    socket = context.socket(zmq.ROUTER)
    socket.bind("tcp://*:5555")
    print("🤖 [Spark Server] ROUTER 正在监听 5555 端口...")

    while True:
        # ROUTER 收到的一定是多帧消息 (Multipart)
        # frames[0]: 客户端身份ID (ZeroMQ 自动生成)
        # frames[1]: 空帧 (Delimiter，DEALER 发送时自动加，或我们手动加)
        # frames[-1]: 真正的 Protobuf 二进制数据
        frames = socket.recv_multipart()
        client_id = frames[0]
        payload = frames[-1]

        # 1. 解析 Observation
        obs = observation_pb2.RobotObservation()
        try:
            obs.ParseFromString(payload)
        except Exception as e:
            print(f"❌ 解析 Observation 失败: {e}")
            continue

        print(f"\n📥 收到观测数据: Message ID={obs.header.message_id}, "
              f"Type={obs.robot_type}, Images={len(obs.images)}, State Dim={len(obs.robot_state)}")

        # 2. 模拟推理耗时 (这里用 50ms 模拟 ACT 推理)
        time.sleep(0.05)

        # 3. 构造 ActionChunk 返回
        chunk = action_chunk_pb2.ActionChunk()
        chunk.header.message_id = obs.header.message_id + 1000 # 假装是新的消息ID
        chunk.header.protocol_version = 1
        chunk.header.timestamp_ns = time.time_ns()
        chunk.observation_id = obs.header.message_id
        chunk.policy_name = "ACT_TEST"
        chunk.model_version = "v1.0"
        chunk.action_space = action_chunk_pb2.PANDA_JOINT_POSITION_V1
        chunk.horizon = 20
        chunk.action_dim = 7
        chunk.action_step_ns = 100_000_000 # 10Hz (100ms)
        chunk.inference_duration_ns = 50_000_000

        
        # 生成 20x7 的假关节角数据，并扁平化
        fake_actions = np.random.uniform(-1.0, 1.0, (20, 7)).astype(np.float32).flatten()
        print(fake_actions[0])
        chunk.actions.extend(fake_actions)

        # 4. 将打包好的数据原路发回
        reply_payload = chunk.SerializeToString()
        
        # ROUTER 发送时，必须把 client_id 带上，ZeroMQ 才能知道发给谁
        # 中间的 b"" 是空帧分隔符
        socket.send_multipart([client_id, b"", reply_payload])
        print(f"📤 已返回 ActionChunk: Obs_ID={chunk.observation_id}, Horizon={chunk.horizon}")

if __name__ == "__main__":
    run_server()