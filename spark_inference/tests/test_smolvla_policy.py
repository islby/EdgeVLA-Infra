from unittest.mock import Mock

import numpy as np
import pytest
import torch

from edgevla_client.policies.smolvla_policy import SmolVLAPolicyWrapper


def test_returns_postprocessed_prefix():
    policy = SmolVLAPolicyWrapper("test", "cpu", 10, 200)
    policy.chunk_size = 50
    policy.preprocessor = Mock(return_value={"tokens": "encoded"})
    raw = torch.arange(350, dtype=torch.float32).reshape(1, 50, 7)
    policy.model = Mock()
    policy.model.predict_action_chunk.return_value = raw
    policy.postprocessor = lambda batch: {"action": batch["action"] + 1}
    obs = {"task": "open the middle drawer of the cabinet"}
    result = policy.predict_action_chunk(obs)
    policy.preprocessor.assert_called_once_with(obs)
    policy.model.predict_action_chunk.assert_called_once_with({"tokens": "encoded"})
    np.testing.assert_array_equal(result, raw[0, :10].numpy() + 1)
    raw[0, 0, 0] = torch.nan
    with pytest.raises(ValueError, match="Invalid postprocessed"):
        policy.predict_action_chunk(obs)
