"""Export just one velocity evaluation. Keep image encoding and Euler updates in PyTorch."""
from contextlib import ExitStack
from unittest.mock import patch
import torch
from transformers import DynamicCache
from profile_smol import load, predict
from expert import projections


def flatten(cache):
    return [v for layer in cache.layers for v in (layer.keys, layer.values)]


def project_prefix(flow, tensors):
    result = list(tensors)
    for index, proj in projections(flow).items():
        x = tensors[index].transpose(1,2).to(proj.weight.dtype).flatten(2)
        result[index] = proj(x).unsqueeze(1)
    return result


class Step(torch.nn.Module):
    def __init__(self, flow):
        super().__init__()
        self.flow = flow

    def forward(self, mask, x, t, *prefix):
        cache = DynamicCache()
        for i in range(16):
            cache.update(prefix[2*i], prefix[2*i+1], i)
        return self.flow.denoise_step(mask, cache, x, t)


@torch.no_grad()
def main():
    policy, samples = load()
    flow = policy.model.model
    original = flow.denoise_step
    inputs = []

    def record(prefix_pad_masks, past_key_values, x_t, timestep):
        if not inputs:
            inputs.extend([prefix_pad_masks, x_t, timestep, *flatten(past_key_values)])
        return original(prefix_pad_masks, past_key_values, x_t, timestep)

    with patch.object(flow,'denoise_step',record):
        predict(policy, samples[0])
    step = Step(flow).eval()
    reference = step(*inputs)
    for name in ('plain','projected'):
        with ExitStack() as stack:
            if name == 'projected':
                inputs[3:] = project_prefix(flow, inputs[3:])
                for proj in projections(flow).values():
                    stack.enter_context(patch.object(proj,'forward',lambda x: x))
            torch.testing.assert_close(step(*inputs), reference, rtol=0, atol=0)
            print(name, [(t.shape,t.dtype) for t in inputs[:7]])
            torch.onnx.export(step, tuple(inputs), '../'+name+'.onnx',
                              input_names=['mask','x','t']+[f'kv{i}' for i in range(32)],
                              output_names=['velocity'], opset_version=18, dynamo=False)
            print('exported', name)


if __name__ == '__main__':
    main()
