"""Seed the first real prediction, after the configured single synthetic warmup."""
from unittest.mock import patch

import torch
from edgevla_client.config.runtime_config import read_spark_config
from edgevla_client.main import run_server
from edgevla_client.policies.smolvla_policy import SmolVLAPolicyWrapper

cfg = read_spark_config()
predict = SmolVLAPolicyWrapper.predict_action_chunk
calls = 0
def predict_seeded(self, observation):
    global calls
    if calls == cfg.data["policy"]["warmup_count"]:
        torch.manual_seed(0)
        print("Policy RNG seeded at first real observation", flush=True)
    calls += 1
    return predict(self, observation)

with patch.object(SmolVLAPolicyWrapper, "predict_action_chunk", predict_seeded):
    run_server(cfg)
