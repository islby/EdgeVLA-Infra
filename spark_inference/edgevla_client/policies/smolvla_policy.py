import numpy as np
import torch

from edgevla_client.policies.base_policy import BasePolicy


class SmolVLAPolicyWrapper(BasePolicy):
    def __init__(self, checkpoint, device, n_action_steps, max_horizon):
        self.checkpoint = checkpoint
        self.device = device
        self.n_action_steps = n_action_steps
        self.max_horizon = max_horizon

    def load(self):
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        from lerobot.policies.smolvla import processor_smolvla  # registers the task text step
        from lerobot.processor import PolicyProcessorPipeline

        config = PreTrainedConfig.from_pretrained(self.checkpoint)
        if config.type != "smolvla":
            raise ValueError(f"Expected a SmolVLA checkpoint, got {config.type}")
        self.chunk_size = config.chunk_size
        if self.n_action_steps is None:
            self.n_action_steps = config.n_action_steps
        if not 1 <= self.n_action_steps <= min(self.chunk_size, self.max_horizon):
            raise ValueError("n_action_steps exceeds the checkpoint or transport horizon")
        config.device = self.device
        self.model = SmolVLAPolicy.from_pretrained(self.checkpoint, config=config).to(self.device).eval()
        self.preprocessor = PolicyProcessorPipeline.from_pretrained(
            self.checkpoint, config_filename="policy_preprocessor.json",
            overrides={"device_processor": {"device": self.device}},
        )
        self.postprocessor = PolicyProcessorPipeline.from_pretrained(
            self.checkpoint, config_filename="policy_postprocessor.json",
        )
        print(f"SmolVLA checkpoint={self.checkpoint} chunk_size={self.chunk_size} "
              f"n_action_steps={self.n_action_steps}", flush=True)

    @torch.inference_mode()
    def predict_action_chunk(self, observation):
        if not observation["task"].strip():
            raise ValueError("SmolVLA requires a LIBERO task instruction")
        batch = self.preprocessor(observation)
        raw = self.model.predict_action_chunk(batch)
        if tuple(raw.shape) != (1, self.chunk_size, 7):
            raise ValueError(f"Unexpected SmolVLA action shape {tuple(raw.shape)}")
        prefix = raw[:, :self.n_action_steps]
        actions = self.postprocessor({"action": prefix.cpu()})["action"][0].float().cpu().numpy()
        if actions.shape != (self.n_action_steps, 7) or not np.isfinite(actions).all():
            raise ValueError("Invalid postprocessed SmolVLA actions")
        return actions

    def reset(self):
        self.model.reset()

    def get_metadata(self):
        return {"model_name": "smolvla", "action_dim": 7, "chunk_size": self.chunk_size,
                "n_action_steps": self.n_action_steps}
