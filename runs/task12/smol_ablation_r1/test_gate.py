"""GPU numerical regression gate using the exact rollout noise."""
import torch
from profile_smol import load, predict
from expert import Variant


@torch.inference_mode()
def test_request_scope():
    policy, samples = load()
    cases = [samples[0], samples[22], samples[0]]
    ref = [predict(policy, s)[0] for s in cases]
    with Variant(policy, 'reuse') as variant:
        for sample, expected in zip(cases, ref):
            actual, _ = predict(policy, sample)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            assert variant.misses == 16 and variant.hits == 144
