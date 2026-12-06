"""Exercise the runner's real REQ socket against a controllable local ROUTER."""
from time import monotonic, sleep

import pytest
import zmq

from libero_simulator.agent_client import AgentClient
from libero_simulator.proto import agent_pb2, observation_pb2


def receive_request(router):
    assert router.poll(1000), "AgentRequest did not reach the server"
    *route, tag, payload = router.recv_multipart()
    assert tag == b"agent.v1" and route[-1] == b""
    return route, agent_pb2.AgentRequest.FromString(payload)


def send_start(router, route, request_id):
    decision = agent_pb2.AgentDecision(request_id=request_id, command=agent_pb2.START,
                                       skill_id="open_middle_drawer")
    router.send_multipart(route + [decision.SerializeToString()])


@pytest.mark.parametrize("episode,attempt", [(1, 2), (2, 1)], ids=["new-attempt", "new-episode"])
def test_late_start_cannot_start_current_request(episode, attempt):
    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as router:
        endpoint = "inproc://agent-test"
        router.bind(endpoint)
        client = AgentClient(ctx, endpoint, timeout_s=3)
        obs = observation_pb2.RobotObservation(task_instruction="open the middle drawer of the cabinet")
        try:
            client.request_start(1, obs, 100_000_000)
            old_route, old = receive_request(router)
            client.request_start(episode, obs, 100_000_000, attempt=attempt)
            current_route, current = receive_request(router)
            assert (old.episode_id, old.attempt, old.header.message_id) == (1, 1, 1)
            assert (current.episode_id, current.attempt, current.header.message_id) == (episode, attempt, 2)

            send_start(router, old_route, old.header.message_id)
            until = monotonic() + 0.1
            while monotonic() < until:
                assert client.poll_start() is None
                sleep(0.001)

            send_start(router, current_route, current.header.message_id)
            assert client.socket.poll(1000), "Matching START did not arrive"
            assert client.poll_start() == "open_middle_drawer"
        finally:
            client.close()
