import time

import zmq

from edgevla_runtime.skills import SKILLS
from libero_simulator.proto import agent_pb2


class AgentAborted(RuntimeError):
    pass


class AgentClient:
    """One pending decision per runner. A new attempt supersedes the old request."""

    def __init__(self, context, endpoint, timeout_s):
        self.socket = context.socket(zmq.REQ)
        self.socket.setsockopt(zmq.REQ_RELAXED, 1)
        self.socket.setsockopt(zmq.REQ_CORRELATE, 1)
        self.socket.connect(endpoint)
        self.timeout_s = timeout_s
        self.request_id = 0
        self.deadline = None

    def request_start(self, episode, observation, action_step_ns, attempt=1, completed_skill=""):
        self.request_id += 1
        request = agent_pb2.AgentRequest(episode_id=episode, task_instruction=observation.task_instruction,
                                         execution_state=agent_pb2.SUCCESS if completed_skill else agent_pb2.IDLE,
                                         active_skill_id=completed_skill, attempt=attempt, action_step_ns=action_step_ns)
        request.header.message_id = self.request_id
        request.header.timestamp_ns = time.monotonic_ns()
        request.header.protocol_version = 1
        request.images.extend(observation.images)
        self.socket.send_multipart([b"agent.v1", request.SerializeToString()], flags=zmq.NOBLOCK)
        self.deadline = time.monotonic() + self.timeout_s

    def poll_start(self):
        if self.deadline is None:
            raise RuntimeError("No pending Agent request")
        if time.monotonic() >= self.deadline:
            raise TimeoutError(f"Agent START timeout for request {self.request_id}")
        try:
            payload = self.socket.recv(flags=zmq.NOBLOCK)
        except zmq.Again:
            return None
        decision = agent_pb2.AgentDecision.FromString(payload)
        if decision.request_id != self.request_id:
            raise ValueError(f"Unexpected Agent reply {decision.request_id}, expected {self.request_id}")
        self.reason = decision.reason
        if decision.command == agent_pb2.ABORT:
            raise AgentAborted(decision.reason)
        if decision.command != agent_pb2.START or decision.skill_id not in SKILLS:
            raise ValueError(f"Agent did not start a known skill: {decision}")
        self.deadline = None
        return decision.skill_id

    def close(self):
        self.socket.close(linger=0)
