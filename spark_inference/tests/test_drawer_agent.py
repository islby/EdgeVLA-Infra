from pathlib import Path
from unittest.mock import Mock

import pytest
import numpy as np
import torch

from edgevla_client.agents.qwen_vl_agent import QwenVLAgent
from edgevla_client.scripts.evaluate_drawer_agent import SKILLS, evaluate_pair
from edgevla_client.transport.protocol_codec import ProtocolCodec

PAIR = Path(__file__).resolve().parents[2] / "runs/task8/drawer_pair_r2"


@pytest.mark.parametrize("second,accepted", [(SKILLS[1], True), ("maybe both", False)])
def test_pair_scoring(second, accepted):
    agent = QwenVLAgent(device="cpu")
    agent.processor = Mock()
    agent.processor.apply_chat_template.side_effect = ["formatted prompt A", "formatted prompt B"]
    agent.model = Mock()
    prompt_ids = torch.tensor([[11, 12]])
    batch = Mock()
    batch.to.return_value = {"input_ids": prompt_ids}
    agent.processor.return_value = batch
    agent.model.generate.return_value = torch.tensor([[11, 12, 13]])
    agent.processor.batch_decode.side_effect = [[SKILLS[0]], [second]]

    rows = evaluate_pair(agent, PAIR)
    assert [row["passed"] for row in rows] == [True, accepted]
    assert rows[1]["skill_id"] == (second if accepted else None)
    assert rows[1]["raw_output"] == second
    assert all(row["decision_ms"] > 0 for row in rows)
    for call in agent.processor.batch_decode.call_args_list:
        assert call.args[0].tolist() == [[13]]
    for row, call, template in zip(rows, agent.processor.call_args_list,
                                   agent.processor.apply_chat_template.call_args_list):
        obs = ProtocolCodec.decode_observation((PAIR / row["sample"] / "observation.pb").read_bytes())
        assert row["prompt"] == call.kwargs["text"][0]
        images = call.kwargs["images"]
        assert len(images) == 2
        for img, name in zip(images, ("camera_main", "camera_wrist")):
            np.testing.assert_array_equal(img, obs.images[name])
        prompt = str(template.args[0])
        assert obs.task_instruction in prompt and all(skill in prompt for skill in SKILLS)
        assert row["sample"] not in prompt
