from collections import deque


class PrefixExecutor:
    """Execute one reply in order and request a fresh observation at its boundary."""

    def __init__(self):
        self.actions = deque()
        self.pending_id = None

    def accepts(self, observation_id):
        return self.pending_id is not None and observation_id == self.pending_id

    def push_chunk(self, actions):
        self.actions.extend(actions)
        self.pending_id = None

    def get_next_action(self):
        return self.actions.popleft() if self.actions else None

    def clear(self):
        self.actions.clear()
        self.pending_id = None
