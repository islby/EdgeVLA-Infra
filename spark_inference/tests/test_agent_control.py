import threading

import zmq

from edgevla_client.transport import agent_pb2, control_pb2
from edgevla_client.transport.ZmqPolicyServer import ZmqPolicyServer, drawer_rule


def test_ready_during_pending_decision():
    started, release = threading.Event(), threading.Event()

    def slow_rule(request):
        started.set()
        assert release.wait(4)
        return drawer_rule(request)

    server = ZmqPolicyServer(bind_ip="127.0.0.1", port="*", ready_port="*",
                             policy_name="smolvla", backend_name="pytorch",
                             action_step_ns=100000000, agent_handler=slow_rule)
    ctx = zmq.Context()
    try:
        endpoint = server.control.getsockopt_string(zmq.LAST_ENDPOINT)
        agent = ctx.socket(zmq.REQ)
        agent.connect(endpoint)
        ready = ctx.socket(zmq.REQ)
        ready.setsockopt(zmq.REQ_CORRELATE, 1)
        ready.connect(endpoint)
        server.start()
        request = agent_pb2.AgentRequest(task_instruction="open the middle drawer of the cabinet",
                                         execution_state=agent_pb2.IDLE)
        request.header.message_id = 42
        request.header.protocol_version = 1
        agent.send_multipart([b"agent.v1", request.SerializeToString()])
        assert started.wait(1)
        ready.send(control_pb2.Hello(client_name="traj_bridge", protocol_version=1).SerializeToString())
        assert ready.poll(1000)
        assert control_pb2.Ready.FromString(ready.recv()).policy_name == "smolvla"
        release.set()
        assert agent.poll(1000)
        decision = agent_pb2.AgentDecision.FromString(agent.recv())
        assert (decision.request_id, decision.command, decision.skill_id) == (
            42, agent_pb2.START, "open_middle_drawer")
    finally:
        release.set()
        server.stop()
        ctx.destroy(linger=0)


def test_observation_does_not_block_start_or_ready():
    import json
    from edgevla_client.transport import observation_pb2
    started, release = threading.Event(), threading.Event()

    def observe(frame):
        assert frame.camera_name == "camera_agent"
        started.set()
        assert release.wait(4)
        return "open"

    server = ZmqPolicyServer(bind_ip="127.0.0.1", port="*", ready_port="*",
                             policy_name="smolvla", backend_name="pytorch",
                             action_step_ns=100000000, observer=observe)
    ctx = zmq.Context()
    try:
        endpoint = server.control.getsockopt_string(zmq.LAST_ENDPOINT)
        observer = ctx.socket(zmq.REQ)
        control = ctx.socket(zmq.REQ)
        for socket in (observer, control):
            socket.connect(endpoint)
        server.start()
        frame = observation_pb2.ImageFrame(camera_name="camera_agent", encoding="jpeg", data=b"test")
        observer.send_multipart([b"observe.v1", b"52", frame.SerializeToString()])
        assert started.wait(1)
        control.send(control_pb2.Hello(client_name="bridge", protocol_version=1).SerializeToString())
        assert control.poll(1000)
        assert control_pb2.Ready.FromString(control.recv()).policy_name == "smolvla"
        request = agent_pb2.AgentRequest(task_instruction="open the middle drawer of the cabinet",
                                         execution_state=agent_pb2.IDLE)
        request.header.message_id = 7
        request.header.protocol_version = 1
        control.send_multipart([b"agent.v1", request.SerializeToString()])
        assert control.poll(1000)
        assert agent_pb2.AgentDecision.FromString(control.recv()).command == agent_pb2.START
        release.set()
        assert observer.poll(1000)
        result = json.loads(observer.recv())
        assert (result["request_id"], result["raw"], result["status"]) == (52, "open", "ok")
        assert result["decision_ms"] >= 0
    finally:
        release.set()
        server.stop()
        ctx.destroy(linger=0)


def test_terminal_retry_is_idempotent_and_mismatch_is_rejected(tmp_path):
    import json
    from uuid import uuid4

    server = ZmqPolicyServer(bind_ip="127.0.0.1", port="*", ready_port="*",
                             policy_name="smolvla", backend_name="pytorch",
                             action_step_ns=100000000, terminal_directory=tmp_path)
    event = dict(event_id=uuid4().hex, episode_id=1, step=180, outcome="success", image="frame.jpg")
    try:
        with zmq.Context() as ctx, ctx.socket(zmq.REQ) as client:
            client.connect(server.control.getsockopt_string(zmq.LAST_ENDPOINT))
            server.start()
            for status, step in [("stored", 180), ("stored", 180), ("error", 181)]:
                client.send_multipart([b"terminal.v1", json.dumps(dict(event,step=step)).encode()])
                assert client.poll(2000)
                assert client.recv_json()["status"] == status
        path, = tmp_path.glob("*.json")
        assert json.loads(path.read_text()) == event
    finally:
        server.stop()
