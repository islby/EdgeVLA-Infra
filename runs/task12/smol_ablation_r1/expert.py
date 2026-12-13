"""Single-worker, inference-only adapters for the pinned LeRobot checkout."""
from contextlib import ExitStack
from unittest.mock import patch


def projections(flow):
    model = flow.vlm_with_expert
    assert model.num_vlm_layers == model.num_expert_layers == 16
    assert model.self_attn_every_n_layers == 2 and model.attention_mode == 'cross_attn'
    return {2*i+j: proj for i, layer in enumerate(model.lm_expert.layers) if i % 2
            for j, proj in enumerate((layer.self_attn.k_proj, layer.self_attn.v_proj))}


class Variant(ExitStack):
    def __init__(self, policy, mode):
        super().__init__()
        self.mode = mode
        self.flow = policy.model.model
        self.cache = {}
        self.hits = self.misses = 0

    def __enter__(self):
        super().__enter__()
        if self.mode == 'base':
            return self
        if self.mode in ('plain', 'projected'):
            from runtime_step import Runner
            runner = Runner(self.flow, self.mode)
            self.enter_context(patch.object(self.flow, 'denoise_step', runner))
            self.callback(runner.reset)
            return self
        if self.mode != 'reuse':
            raise ValueError(self.mode)
        for index, proj in projections(self.flow).items():
            self.enter_context(patch.object(proj, 'forward', self.memoize(index, proj.forward)))
        original = self.flow.sample_actions

        def scoped(*args, **kwargs):
            self.hits = self.misses = 0
            try:
                return original(*args, **kwargs)
            finally:
                self.cache.clear()

        self.enter_context(patch.object(self.flow, 'sample_actions', scoped))
        return self

    def memoize(self, index, fn):
        def project(x):
            if index not in self.cache:
                self.cache[index] = fn(x)
                self.misses += 1
            else:
                self.hits += 1
            return self.cache[index]
        return project
