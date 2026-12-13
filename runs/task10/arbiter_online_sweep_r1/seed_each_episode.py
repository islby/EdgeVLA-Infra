"""Seed each fresh runner's first observation; keep the paired service warm."""
from unittest.mock import patch

import torch
from edgevla_client.config.runtime_config import read_spark_config
from edgevla_client.main import run_server
from edgevla_client.policies.smolvla_policy import SmolVLAPolicyWrapper
from edgevla_client.transport.protocol_codec import ProtocolCodec

decode = ProtocolCodec.decode_observation
predict = SmolVLAPolicyWrapper.predict_action_chunk
restart = False


def mark_first(payload):
    global restart
    obs = decode(payload)
    restart = obs is not None and obs.observation_id == 1
    return obs


def seeded_predict(policy, observation):
    global restart
    if restart:
        policy.reset()
        torch.manual_seed(0)
        restart = False
    return predict(policy, observation)


with patch.object(ProtocolCodec, "decode_observation", staticmethod(mark_first)), \
     patch.object(SmolVLAPolicyWrapper, "predict_action_chunk", seeded_predict):
    run_server(read_spark_config())
