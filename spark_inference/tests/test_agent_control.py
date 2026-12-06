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
