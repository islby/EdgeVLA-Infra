import time
import zmq

class ZmqPolicyServer:
    def __init__(self,bind_ip: str = "192.168.5.36", port:int = 5555):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)
        bind_addr = f"tcp://{bind_ip}:{port}"
        self.socket.bind(bind_addr)
        self.is_running = False
    def start(self):
        print(f"🚀 ZmqPolicyServer start, listening {self.socket.getsockopt(zmq.LAST_ENDPOINT).decode()}")
        self.is_running = True
    def stop(self):
        self.socket.close()
        self.context.term();
        self.is_running = False
        print("🛑 ZmqPolicyServer closed")
    def receive_latest_observation(self):
        """
        阻塞等待至少一个 Observation，然后抽干当前接收队列，
        只返回最新的一条。

        Returns:
            client_id: 最新消息所属客户端
            payload: 最新 Observation 二进制数据
            dropped: 被覆盖的旧 Observation 数量
        """

        # 1. 阻塞等待第一条
        frames = self.socket.recv_multipart()

        if len(frames) < 2:
            raise RuntimeError(
                f"Invalid ROUTER message: expected >= 2 frames, got {len(frames)}"
            )

        latest_client_id = frames[0]
        latest_payload = frames[-1]
        dropped = 0

        # 2. 抽干此刻已经积压在 ROUTER socket 中的消息
        while True:
            try:
                frames = self.socket.recv_multipart(flags=zmq.NOBLOCK)

                if len(frames) < 2:
                    # 非法消息直接丢弃并计数
                    dropped += 1
                    continue

                latest_client_id = frames[0]
                latest_payload = frames[-1]
                dropped += 1

            except zmq.Again:
                # 当前接收队列已经为空
                break

        return latest_client_id, latest_payload, dropped

    def send_action(self, client_id, action_bytes):
        """Send the packaged ActionChunk back to the specified client."""
        self.socket.send_multipart([client_id, b"", action_bytes])
        print(f"sended to {client_id} , {len(action_bytes)} bytes")
