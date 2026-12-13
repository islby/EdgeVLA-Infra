"""Paired, fixed-noise comparison with per-step gates outside timed runs."""
from pathlib import Path
import json
from time import perf_counter
from unittest.mock import patch
import numpy as np
import torch
from expert import Variant
from profile_smol import load, predict, stats

ROOT = Path(__file__).resolve().parent
MODES = ['base','reuse','plain','projected']


def capture(policy, sample):
    flow = policy.model.model
    fn = flow.denoise_step
    velocities = []
    def trace(*args, **kwargs):
        y = fn(*args, **kwargs)
        velocities.append(y.detach().clone())
        return y
    with patch.object(flow,'denoise_step',trace):
        raw, final = predict(policy, sample)
    assert len(velocities) == 10 and raw.shape == (1,50,7) and final.shape == (10,7)
    return torch.stack(velocities).cpu().numpy(), raw.cpu().numpy(), final


def errors(outputs, refs):
    row = {}
    for label, x, ref in zip(('velocity','full','final'), outputs, refs):
        assert np.isfinite(x).all()
        err = np.abs(x.astype(float)-ref)
        row[label+'_max'] = float(err.max())
        row[label+'_mean'] = float(err.mean())
        row[label+'_rel'] = float(np.linalg.norm(err)/max(np.linalg.norm(ref),1e-12))
        if label == 'velocity':
            row['per_step_max'] = err.reshape(10,-1).max(1).tolist()
    return row


@torch.inference_mode()
def main():
    policy, samples = load()
    refs = [capture(policy,s) for s in samples]
    gates = {}
    for mode in MODES[1:]:
        with Variant(policy,mode):
            rows = [errors(capture(policy,s), ref) for s,ref in zip(samples,refs)]
        gates[mode] = rows
        print(mode,{k:max(r[k] for r in rows) for k in rows[0] if k!='per_step_max'})
        (ROOT/'gate.json').write_text(json.dumps(gates,indent=2)+'\n')
    times = []
    for cycle in range(4):
        for mode in MODES[cycle:]+MODES[:cycle]:
            with Variant(policy, mode):
                for sample in samples[:10]:
                    predict(policy,sample)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                elapsed = []
                for sample in samples:
                    start = perf_counter()
                    predict(policy, sample)
                    elapsed.append((perf_counter()-start)*1000)
                times.append(dict(cycle=cycle,mode=mode,ms=elapsed,
                                  peak_torch_bytes=torch.cuda.max_memory_allocated()))
                print(cycle,mode,stats(elapsed))
                (ROOT/'timing.json').write_text(json.dumps(times,indent=2)+'\n')


if __name__ == '__main__':
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
