from unittest.mock import Mock
import cv2
import numpy as np
import pytest

from edgevla_client.agents.skill_planner import select_skill
from edgevla_client.transport import agent_pb2


@pytest.mark.parametrize("raw,command,skill", [
    ("open_middle_drawer | User asks for the middle drawer.", agent_pb2.START, "open_middle_drawer"),
    ("open_top_drawer_and_put_bowl_inside | The bowl goes inside.", agent_pb2.START,
     "open_top_drawer_and_put_bowl_inside"),
    ("ABORT | No microwave skill.", agent_pb2.ABORT, ""),
    ("other | unsupported", agent_pb2.ABORT, ""),
    ("open_middle_drawer", agent_pb2.START, "open_middle_drawer"),
])
def test_selection_requires_known_skill_and_reason(raw, command, skill):
    request = agent_pb2.AgentRequest(task_instruction="用户目标", execution_state=agent_pb2.IDLE)
    request.header.message_id = 42
    for name in ["camera_wrist", "camera_main"]:
        ok, jpeg = cv2.imencode(".jpg", np.zeros((8, 8, 3), dtype=np.uint8))
        assert ok
        request.images.add(camera_name=name, width=8, height=8, encoding="jpeg", data=jpeg.tobytes())
    model = Mock()
    model.answer_images.side_effect = [(raw, "prompt"), ("The goal requests the middle drawer.", "explain")]
    model.answer_text.return_value = ("yes", "check")
    result = select_skill(model, request)
    assert (result.request_id, result.command, result.skill_id) == (42, command, skill)
    prompt, views = model.answer_images.call_args_list[0].args
    assert "用户目标" in prompt and [name for name, _ in views] == ["camera_main", "camera_wrist"]

    if command == agent_pb2.START:
        model.answer_images.side_effect = [(raw + " | reason" if "|" not in raw else raw, "prompt")]
        model.answer_text.return_value = ("no", "check")
        rejected = select_skill(model, request)
        assert rejected.command == agent_pb2.ABORT and not rejected.skill_id


def test_ordered_plan_requires_matching_completion():
    from edgevla_client.agents.skill_planner import DrawerPlan
    model = Mock()
    model.answer_text.return_value = ("A,B", "prompt")
    plan = DrawerPlan(model)
    req = agent_pb2.AgentRequest(episode_id=1, attempt=1, task_instruction="先中层，再把碗收进上层",
                                 execution_state=agent_pb2.IDLE)
    req.header.message_id = 1
    assert plan(req).skill_id == "open_middle_drawer"
    req.execution_state = agent_pb2.SUCCESS
    req.active_skill_id = "open_middle_drawer"
    req.header.message_id = 2
    req.episode_id = 2
    assert plan(req).command == agent_pb2.ABORT
    req.episode_id = 1
    assert plan(req).skill_id == "open_top_drawer_and_put_bowl_inside"
    assert plan(req).command == agent_pb2.ABORT
    req.execution_state = agent_pb2.IDLE
    req.active_skill_id = ""
    model.answer_text.return_value = ("B,A", "prompt")
    assert plan(req).command == agent_pb2.ABORT
