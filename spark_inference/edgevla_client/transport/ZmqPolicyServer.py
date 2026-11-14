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
    def receive_observation(self):
        """
        Blocking wait to receive the Observation sent from C++
        return: (client_id, binary_payload)
        """
        frames = self.socket.recv_multipart()
        client_id = frames[0]  
        payload = frames[-1]   
        return client_id, payload

    def send_action(self, client_id, action_bytes):
        """Send the packaged ActionChunk back to the specified client."""
        self.socket.send_multipart([client_id, b"", action_bytes])
        print(f"sended to {client_id} , {len(action_bytes)} bytes")
