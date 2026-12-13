"""Supplemental event intervals for Euler orchestration and individual expert calls."""
from pathlib import Path
from unittest.mock import patch
import json
import torch
from profile_smol import load, predict, stats


@torch.inference_mode()
def main():
    from lerobot.policies.smolvla import modeling_smolvla as smol
    policy, samples = load()
    flow = policy.model.model
    original = flow.denoise_step
    integrate = smol.euler_integrate
    for sample in samples[:10]:
        predict(policy, sample)

    def measure(fn, intervals):
        def measured(*args, **kwargs):
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            out = fn(*args, **kwargs)
            stop.record()
            intervals.append((start, stop))
            return out
        return measured

    rows = []
    outer, inner = [], []
    with patch.object(smol,'euler_integrate',measure(integrate,outer)), \
         patch.object(flow,'denoise_step',measure(original,inner)):
        for i, sample in enumerate(samples):
            outer.clear()
            inner.clear()
            predict(policy, sample)
            assert len(outer)==1 and len(inner)==10
            start, end = outer[0]
            end.synchronize()
            durations = [a.elapsed_time(b) for a,b in inner]
            total = start.elapsed_time(end)
            rows.append(dict(step=i*4, expert_ms=durations, integration_ms=total,
                             outside_expert_ms=total-sum(durations)))
    result = dict(rows=rows, integration_ms=stats([r['integration_ms'] for r in rows]),
                  outside_expert_ms=stats([r['outside_expert_ms'] for r in rows]),
                  per_step=[stats([r['expert_ms'][j] for r in rows]) for j in range(10)])
    Path(__file__).with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['integration_ms'],result['outside_expert_ms'])


if __name__ == '__main__':
    main()
