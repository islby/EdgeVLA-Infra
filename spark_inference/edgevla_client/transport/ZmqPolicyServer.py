import threading
import uuid

import zmq
from google.protobuf.message import DecodeError

from edgevla_client.transport import control_pb2


class ZmqPolicyServer:
    """Serve READY and policy traffic on separate sockets so inference cannot delay readiness probes."""

    def __init__(self, *, bind_ip, port, ready_port, policy_name, backend_name, action_step_ns):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)
        self.control = self.context.socket(zmq.REP)
        self.is_running = False
        self._stopping = threading.Event()
        self._control_thread = None
        self.session = uuid.uuid4().hex.encode("ascii")
        self.ready = control_pb2.Ready(
            session_id=self.session.decode("ascii"), policy_name=policy_name,
            backend_name=backend_name, action_step_ns=action_step_ns,
        ).SerializeToString()
        try:
            self.socket.bind(f"tcp://{bind_ip}:{port}")
            self.control.bind(f"tcp://{bind_ip}:{ready_port}")
        except Exception:
            self.stop()
            raise

    def start(self):
        self._control_thread = threading.Thread(target=self._serve_hello, name="ready-rep")
        self._control_thread.start()
        self.is_running = True
        ready = control_pb2.Ready.FromString(self.ready)
        print(f"READY session={ready.session_id} policy={ready.policy_name} backend={ready.backend_name}", flush=True)

    def stop(self):
        self.is_running = False
        self._stopping.set()
        if self._control_thread is not None:
            self._control_thread.join()
        self.socket.close(linger=0)
        self.control.close(linger=0)
        self.context.term()

    def _serve_hello(self):
        while not self._stopping.is_set():
            if self.control.poll(100):
                self._answer_hello()

    def _answer_hello(self):
        frames = self.control.recv_multipart()
        hello = control_pb2.Hello()
        if len(frames) == 1:
            try:
                hello.ParseFromString(frames[0])
            except DecodeError:
                hello.Clear()
        # REP must reply even to malformed requests. An empty Ready fails validation.
        valid = hello.protocol_version == 1 and bool(hello.client_name)
        self.control.send(self.ready if valid else b"")

    def receive_latest_observation(self):
        while True:
            self.socket.poll()
            latest = None
            dropped = 0
            while True:
                try:
                    frames = self.socket.recv_multipart(flags=zmq.NOBLOCK)
                except zmq.Again:
                    break
                if len(frames) == 3 and frames[1] == self.session:
                    dropped += int(latest is not None)
                    latest = frames
            if latest is not None:
                return latest[0], latest[2], dropped

    def send_action(self, client_id, action_bytes):
        self.socket.send_multipart([client_id, self.session, action_bytes])
