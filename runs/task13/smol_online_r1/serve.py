"""Pair experiments only. Both arms keep the same resident engine and model."""
from pathlib import Path
from unittest.mock import patch
import torch
from edgevla_client.config.runtime_config import read_spark_config
from edgevla_client.main import run_server
from edgevla_client.policies.smolvla_policy import SmolVLAPolicyWrapper
from edgevla_client.transport.protocol_codec import ProtocolCodec
from runtime_step import Runner

decode = ProtocolCodec.decode_observation
predict = SmolVLAPolicyWrapper.predict_action_chunk
load = SmolVLAPolicyWrapper.load
first = False


def load_both(policy):
    load(policy)
    flow = policy.model.model
    policy.eager = flow.denoise_step
    policy.trt = Runner(flow, 'plain')


def mark(payload):
    global first
    obs = decode(payload)
    first = obs is not None and obs.observation_id == 1
    return obs


def paired(policy, observation):
    global first
    flow = policy.model.model
    if first:
        arm = Path('../arm').read_text().strip()
        flow.denoise_step = {'base':policy.eager,'plain':policy.trt}[arm]
        policy.trt.reset()
        policy.reset()
        torch.manual_seed(0)
        print('ACTIVE',arm,flush=True)
        first = False
    if not hasattr(policy,'primed'):
        predict(policy,observation)
        flow.denoise_step = policy.trt
        predict(policy,observation)
        flow.denoise_step = policy.eager
        policy.primed = True
        policy.reset()
    return predict(policy, observation)


with torch.cuda.stream(torch.cuda.Stream()), \
     patch.object(ProtocolCodec,'decode_observation',staticmethod(mark)), \
     patch.object(SmolVLAPolicyWrapper,'load',load_both), \
     patch.object(SmolVLAPolicyWrapper,'predict_action_chunk',paired):
    run_server(read_spark_config())
