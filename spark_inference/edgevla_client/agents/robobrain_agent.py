"""RoboBrain 2.0 shares the Qwen2.5-VL architecture and prompt pipeline."""
from .qwen_vl_agent import QwenVLAgent


class RoboBrainAgent(QwenVLAgent):
    def __init__(self, revision=None, device="cuda"):
        super().__init__(checkpoint="BAAI/RoboBrain2.0-3B", revision=revision, device=device)
