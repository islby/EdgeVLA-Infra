from pathlib import Path
from unittest.mock import Mock

import pytest
import numpy as np
import torch

from edgevla_client.agents.qwen_vl_agent import QwenVLAgent
from edgevla_client.scripts.evaluate_drawer_agent import SKILLS, evaluate_pair
from edgevla_client.transport.protocol_codec import ProtocolCodec

PAIR = Path(__file__).resolve().parents[2] / "runs/task8/drawer_pair_r2"


@pytest.fixture
def agent():
    agent = QwenVLAgent(device="cpu")
    agent.processor = Mock()
    agent.processor.apply_chat_template.side_effect = ["formatted prompt A", "formatted prompt B"]
    agent.model = Mock()
    prompt_ids = torch.tensor([[11, 12]])
    batch = Mock()
    batch.to.return_value = {"input_ids": prompt_ids}
    agent.processor.return_value = batch
    agent.model.generate.return_value = torch.tensor([[11, 12, 13]])
    return agent


@pytest.mark.parametrize("second,accepted", [(SKILLS[1], True), ("maybe both", False)])
def test_pair_scoring(second, accepted, agent):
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

@pytest.mark.parametrize("view,names", [("main", ["camera_main"]), ("wrist", ["camera_wrist"]),
                                        ("both", ["camera_main", "camera_wrist"])])
def test_state_probe(agent, view, names):
    agent.processor.batch_decode.side_effect = [["closed"], ["closed"]]
    rows = evaluate_pair(agent, PAIR, task="drawer-state", view=view)
    assert [row["expected_state"] for row in rows] == ["closed", "open"]
    assert [row["passed"] for row in rows] == [True, False]
    for row, call, template in zip(rows, agent.processor.call_args_list,
                                   agent.processor.apply_chat_template.call_args_list):
        content = template.args[0][0]["content"]
        assert [c["text"] for c in content[:-1] if c["type"] == "text"] == names
        assert sum(c["type"] == "image" for c in content) == len(names)
        assert content[-1]["text"].endswith("open, closed, or uncertain.")
        assert row["goal"] not in content[-1]["text"]
        assert row["prompt"] == call.kwargs["text"][0]
        assert len(call.kwargs["images"]) == len(names)
        obs = ProtocolCodec.decode_observation((PAIR / row["sample"] / "observation.pb").read_bytes())
        for image, name in zip(call.kwargs["images"], names):
            np.testing.assert_array_equal(image, obs.images[name])


def test_main_crop_preserves_state_prompt_and_image_size(agent):
    import cv2
    from edgevla_client.scripts.evaluate_drawer_agent import STATE_QUESTION

    agent.processor.batch_decode.side_effect = [["closed"], ["open"]]
    rows = evaluate_pair(agent, PAIR, task="drawer-state", view="main-crop")
    for row, call, template in zip(rows, agent.processor.call_args_list,
                                   agent.processor.apply_chat_template.call_args_list):
        obs = ProtocolCodec.decode_observation((PAIR / row["sample"] / "observation.pb").read_bytes())
        expected = cv2.resize(obs.images["camera_main"][80:224, 112:256], (256, 256),
                              interpolation=cv2.INTER_LINEAR)
        [image] = call.kwargs["images"]
        np.testing.assert_array_equal(image, expected)
        assert template.args[0][0]["content"] == [
            {"type": "text", "text": "camera_main"}, {"type": "image"},
            {"type": "text", "text": STATE_QUESTION}]
        assert row["passed"]


@pytest.mark.parametrize("answers,passed", [(["B.", "a"], [True, True]), (["B", "B"], [True, False])])
def test_compare_drawers_swaps_pixels_only(agent, answers, passed):
    from edgevla_client.scripts.evaluate_drawer_agent import compare_drawers
    from PIL import Image

    agent.processor.batch_decode.side_effect = [[answer] for answer in answers]
    rows = compare_drawers(agent, PAIR)
    assert [row["expected_letter"] for row in rows] == ["B", "A"]
    assert [row["passed"] for row in rows] == passed
    for row, call in zip(rows, agent.processor.call_args_list):
        for image, name in zip(call.kwargs["images"], row["order"].values()):
            np.testing.assert_array_equal(image, Image.open(PAIR / "main_crop" / f"{name}.png"))
        assert len(call.kwargs["images"]) == 2
    first, second = agent.processor.apply_chat_template.call_args_list
    assert first == second
    content = first.args[0][0]["content"]
    assert [c["text"] for c in content[:-1] if c["type"] == "text"] == ["A", "B"]
    assert "sample_" not in str(content)
