from concurrent.futures import ThreadPoolExecutor
import json
import time
import logging
import threading
import uuid

import zmq
from google.protobuf.message import DecodeError

from edgevla_client.transport import agent_pb2, control_pb2, observation_pb2


def drawer_rule(request):
    decision = agent_pb2.AgentDecision(request_id=request.header.message_id)
    if (request.execution_state == agent_pb2.IDLE and not request.active_skill_id
            and request.task_instruction.strip().lower() == "open the middle drawer of the cabinet"):
        decision.command = agent_pb2.START
        decision.skill_id = "open_middle_drawer"
    else:
        decision.command = agent_pb2.ABORT
        decision.reason = "Unsupported goal or skill state"
    return decision


class ZmqPolicyServer:
    """Serve READY and policy traffic on separate sockets so inference cannot delay readiness probes."""

    def __init__(self, *, bind_ip, port, ready_port, policy_name, backend_name, action_step_ns, agent_handler=drawer_rule, observer=None, supervise=None, terminal_directory=None):
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.ROUTER)
        self.control = self.context.socket(zmq.ROUTER)
        self.terminal_directory = terminal_directory
        self.supervise = supervise
        self.observer = observer
        self.agent_handler = agent_handler
        self.agent_enabled = policy_name == "smolvla"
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
        self._control_thread = threading.Thread(target=self._serve_control, name="control-router")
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

    def _observe(self, request_id, payload, skill_id=None):
        frame = observation_pb2.ImageFrame.FromString(payload)
        if frame.camera_name != "camera_agent" or frame.encoding != "jpeg":
            raise ValueError("Expected camera_agent JPEG")
        start = time.perf_counter()
        raw = self.observer(frame) if skill_id is None else self.observer(frame, skill_id)
        return {"request_id": request_id, "status": "ok", "raw": raw,
                "decision_ms": (time.perf_counter() - start) * 1000}

    def _serve_control(self):
        # This thread owns all control socket I/O, including delayed replies.
        pending = None
        observations = {}
        supervision = None
        with ThreadPoolExecutor(max_workers=1) as worker, ThreadPoolExecutor(max_workers=1) as vision:
            while not self._stopping.is_set():
                if supervision is not None and supervision[0].done():
                    future, route = supervision
                    try:
                        reply = future.result().encode()
                    except Exception:
                        logging.exception("Completion review failed")
                        reply = b"ERROR"
                    self.control.send_multipart(route + [reply])
                    supervision = None
                if pending is not None:
                    future, route, request_id = pending
                    if future.done():
                        try:
                            decision = future.result()
                        except Exception:
                            logging.exception("Agent decision failed")
                            decision = agent_pb2.AgentDecision(command=agent_pb2.ABORT,
                                                               reason="Agent decision failed")
                        decision.request_id = request_id
                        self.control.send_multipart(route + [decision.SerializeToString()])
                        pending = None
                for future in list(observations):
                    if future.done():
                        route, request_id = observations.pop(future)
                        try:
                            result = future.result()
                        except Exception:
                            logging.exception("Drawer observation failed")
                            result = {"request_id": request_id, "status": "error"}
                        self.control.send_multipart(route + [json.dumps(result).encode()])
                if not self.control.poll(10 if pending or observations or supervision else 100):
                    continue
                frames = self.control.recv_multipart()
                # REQ may include a binary correlation ID before the empty delimiter.
                try:
                    split = frames.index(b"", 1) + 1
                except ValueError:
                    continue
                envelope, body = frames[:split], frames[split:]
                reply = b""
                try:
                    if len(body) == 1:
                        hello = control_pb2.Hello.FromString(body[0])
                        if hello.protocol_version == 1 and hello.client_name:
                            reply = self.ready
                    elif ((len(body) == 3 and body[0] == b"observe.v1") or
                          (len(body) == 4 and body[0] == b"observe.v2")):
                        request_id = int(body[1])
                        if self.observer is not None and len(observations) < 2:
                            future = vision.submit(self._observe, request_id, body[-1],
                                                   body[2].decode() if len(body) == 4 else None)
                            observations[future] = envelope, request_id
                            continue
                        status = "disabled" if self.observer is None else "busy"
                        reply = json.dumps({"request_id": request_id, "status": status}).encode()
                    elif len(body) == 2 and body[0] == b"terminal.v1":
                        from edgevla_runtime.terminal_event import store_event

                        try:
                            event = json.loads(body[1])
                            if self.terminal_directory is None:
                                raise ValueError("terminal storage is disabled")
                            store_event(self.terminal_directory, event, ".json")
                            result = dict(status="stored", event_id=event["event_id"], episode_id=event["episode_id"])
                        except (ValueError, TypeError, OSError):
                            logging.exception("Terminal event storage failed")
                            result = dict(status="error")
                        reply = json.dumps(result).encode()
                    elif len(body) == 2 and body[0] == b"supervise.v1":
                        if self.supervise is not None and supervision is None:
                            supervision = worker.submit(self.supervise, json.loads(body[1])), envelope
                            continue
                        reply = b"UNAVAILABLE"
                    elif len(body) == 2 and body[0] == b"agent.v1":
                        request = agent_pb2.AgentRequest.FromString(body[1])
                        request_id = request.header.message_id
                        if (self.agent_enabled and pending is None and request_id
                                and request.header.protocol_version == 1):
                            future = worker.submit(self.agent_handler, request)
                            pending = future, envelope, request_id
                            continue
                        reply = agent_pb2.AgentDecision(request_id=request_id, command=agent_pb2.ABORT,
                                                        reason="Agent busy, disabled or invalid request").SerializeToString()
                except (DecodeError, ValueError):
                    pass
                self.control.send_multipart(envelope + [reply])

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
