"""Time the production SmolVLA path separately from intrusive CUDA event probes."""
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch
from edgevla_client.policies.smolvla_policy import SmolVLAPolicyWrapper
from edgevla_client.transport.protocol_codec import ProtocolCodec

ROOT = Path(__file__).resolve().parent
REV = '1611e7bf8e0769ca05e39c7604fdee32a96dd82d'


def load():
    from huggingface_hub import snapshot_download
    snapshot = snapshot_download('lerobot/smolvla_libero', revision=REV, local_files_only=True)
    policy = SmolVLAPolicyWrapper(snapshot, 'cuda', 10, 200)
    policy.load()
    hashes = json.loads((ROOT.parents[1]/'task10/buffer_arbiter_r1/records/hashes.json').read_text())
    samples = []
    generator = torch.Generator().manual_seed(11)
    for i in range(0, 160, 4):
        name = f'p{i}'
        data = (ROOT/'inputs'/name).read_bytes()
        assert sha256(data).hexdigest() == hashes[name]
        obs = ProtocolCodec.decode_observation(data)
        noise = torch.randn(1, 50, 32, generator=generator).cuda()
        samples.append((obs, noise))
    return policy, samples


def prepare(obs):
    x = ProtocolCodec.prepare_for_model(obs, device='cuda')
    x['task'] = obs.task_instruction
    return x


def predict(policy, sample):
    obs, noise = sample
    batch = policy.preprocessor(prepare(obs))
    raw = policy.model.predict_action_chunk(batch, noise=noise)
    final = policy.postprocessor({'action': raw[:, :10].cpu()})['action'][0].float().cpu().numpy()
    return raw, final


def stats(values):
    return dict(zip(('p50','p95','p99'), np.percentile(values, [50,95,99]).tolist()))


@torch.inference_mode()
def main():
    policy, samples = load()
    flow = policy.model.model
    vlm = flow.vlm_with_expert
    for sample in samples[:10]:
        predict(policy, sample)
    rows = []
    for i, sample in enumerate(samples):
        start = perf_counter()
        raw, final = predict(policy, sample)
        ms = (perf_counter()-start)*1000
        assert raw.shape == (1,50,7) and final.shape == (10,7)
        assert raw.isfinite().all() and np.isfinite(final).all()
        rows.append(dict(step=4*i, pipeline_ms=ms))
    events = defaultdict(list)

    def instrument(obj, name, label):
        fn = getattr(obj, name)
        def measured(*args, **kwargs):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            result = fn(*args, **kwargs)
            b.record()
            events[label].append((a,b))
            return result
        stack.enter_context(patch.object(obj, name, measured))

    with ExitStack() as stack:
        instrument(vlm,'embed_image','image')
        instrument(flow,'embed_prefix','embed_prefix')
        instrument(flow,'denoise_step','expert_step')
        instrument(flow,'sample_actions','sampler')
        instrument(vlm,'forward','vlm_forward')
        for i, layer in enumerate(vlm.lm_expert.layers):
            if i % vlm.self_attn_every_n_layers:
                for name in ('k_proj','v_proj'):
                    instrument(getattr(layer.self_attn,name),'forward',name)
        for row, sample in zip(rows, samples):
            events.clear()
            start = perf_counter()
            batch = policy.preprocessor(prepare(sample[0]))
            pre = perf_counter()
            raw = policy.model.predict_action_chunk(batch, noise=sample[1])
            cpu_start = perf_counter()
            prefix = raw[:,:10].cpu()
            post = perf_counter()
            policy.postprocessor({'action':prefix})
            end = perf_counter()
            torch.cuda.synchronize()
            row.update(prepare_pre_host_ms=(pre-start)*1000, cpu_wait_ms=(post-cpu_start)*1000,
                       post_host_ms=(end-post)*1000)
            for name, pairs in events.items():
                times = [a.elapsed_time(b) for a,b in pairs]
                row[name+'_ms'] = sum(times)
                row[name+'_calls'] = len(times)
                if name == 'vlm_forward':
                    row['prefill_ms'] = times[0]
            assert row['expert_step_calls']==10 and row['k_proj_calls']==row['v_proj_calls']==80
    result = dict(revision=REV, device=torch.cuda.get_device_name(), torch=torch.__version__,
                  instruction=samples[0][0].task_instruction, dtype=str(next(vlm.lm_expert.parameters()).dtype),
                  summary={k:stats([r[k] for r in rows]) for k in rows[0] if k!='step'}, rows=rows)
    (ROOT/'profile.json').write_text(json.dumps(result,indent=2)+'\n')
    print(result['summary'])


if __name__ == '__main__':
    main()
