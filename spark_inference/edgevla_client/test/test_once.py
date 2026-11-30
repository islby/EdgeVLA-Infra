import zmq
import numpy as np
from edgevla_client.transport.protocol_codec import ProtocolCodec

def main():
    codec = ProtocolCodec()
    context = zmq.Context()
    socket = context.socket(zmq.ROUTER)
    socket.bind("tcp://*:5555")

    print("🚀 测试 Server 启动（仅响应一次），等待 C++ 发来 Observation...")

    try:
        # 1. 接收 C++ 端发来的第一帧 Observation
        frames = socket.recv_multipart()
        client_id = frames[0]
        payload = frames[-1]

        # 2. 解析 Observation
        obs = codec.decode_observation(payload)
        if obs is None:
            print("❌ 解析 Observation 失败，退出。")
            return

        print(f"📥 收到 C++ 的 Observation ID: {obs.observation_id}")

        # 3. 构造假数据 (100, 7) 绝对关节角
        start_rad = -2.0
        end_rad = 2.0
        chunk_size = 100
        actions = np.zeros((chunk_size, 7), dtype=np.float32)
        
        for i in range(chunk_size):
            ratio = i / (chunk_size - 1)
            val = start_rad + (end_rad - start_rad) * ratio
            actions[i, 2] = val  # panda_joint1
           

        # 4. 打包成 ActionChunk 发回去
        reply_bytes = codec.encode_action_chunk(
            observation_id=obs.observation_id,
            actions=actions,
            action_step_ns=100_000_000,  # 10 Hz fixture
        )
        socket.send_multipart([client_id, b"", reply_bytes])
        print("📤 已发送唯一的一个 ActionChunk 给 C++ (即将退出)")

    except Exception as e:
        print(f"❌ 发生错误: {e}")
    finally:
        # 5. 确保安全退出
        socket.close()
        context.term()
        print("🛑 测试 Server 已退出。")

if __name__ == "__main__":
    main()