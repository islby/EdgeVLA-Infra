from collections import deque

import numpy as np


class PrefixExecutor:
    """SmolVLA action queue indexed by executed simulation steps."""

    def __init__(self, refill_fraction, joint_distance_threshold):
        self.refill_fraction = refill_fraction
        self.joint_distance_threshold = joint_distance_threshold
        self.actions = deque()
        self.clear()

    def clear(self):
        self.actions.clear()
        self.horizon = 0
        self.pending_id = None
        self.request_step = None
        self.last_joints = None

    def needs_observation(self, joints):
        if self.pending_id is not None:
            return False
        if not self.actions:
            return True
        if len(self.actions) >= self.refill_fraction * self.horizon:
            return False
        return np.linalg.norm(joints - self.last_joints) >= self.joint_distance_threshold

    def begin_request(self, observation_id, step, joints):
        self.pending_id = observation_id
        self.request_step = step
        self.last_joints = joints.copy()

    def accepts(self, observation_id):
        return self.pending_id is not None and observation_id == self.pending_id

    def merge_reply(self, actions, step):
        elapsed = step - self.request_step
        suffix = actions[elapsed:]
        overlap = min(len(self.actions), len(suffix))
        for i in range(overlap):
            self.actions[i] = 0.5 * (self.actions[i] + suffix[i])
        self.actions.extend(suffix[overlap:])
        self.horizon = len(actions)
        self.pending_id = None
        self.request_step = None
        return elapsed, overlap

    def get_next_action(self):
        return self.actions.popleft() if self.actions else None
