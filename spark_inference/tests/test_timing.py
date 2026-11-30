import numpy as np
import pytest
from edgevla_client.benchmarking.timing import CudaStageTimer, quantiles
from edgevla_client.scripts.benchmark_policy import validate_actions


def test_quantiles():
    assert quantiles([1, 2, 3]) == pytest.approx({"p50": 2, "p95": 2.9, "p99": 2.98})


def test_cpu_has_no_cuda_stage():
    with CudaStageTimer("cpu") as timer:
        pass
    assert timer.elapsed_ms is None


def test_actions_must_match_checkpoint_shape_and_be_finite():
    validate_actions(np.zeros((100, 7)), 100)
    for bad in [np.zeros((1, 7)), np.zeros((100, 8)), np.full((100, 7), np.nan)]:
        with pytest.raises(ValueError):
            validate_actions(bad, 100)
