"""Replay varied user goals through the production single-skill selector."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent
from edgevla_client.agents.skill_planner import select_skill
from edgevla_client.transport import agent_pb2

TOP = "open_top_drawer_and_put_bowl_inside"
MIDDLE = "open_middle_drawer"
CASES = [
    ("direct_middle", "打开中层抽屉。", MIDDLE),
    ("direct_top", "请把碗放进上层抽屉。", TOP),
    ("ordinal", "从上往下数第二个抽屉，帮我拉出来。", MIDDLE),
    ("paraphrase", "这只碗收一下，归到柜子最高的那一格。", TOP),
    ("negation", "别碰碗，也不用动上层，拉开中间那格就好。", MIDDLE),
    ("correction", "碗别放中间，我改主意了，放到最上面那格。", TOP),
    ("wrong_object", "把杯子放进上层抽屉。", None),
    ("wrong_direction", "把上层抽屉里的碗拿出来放回桌上。", None),
    ("extra_requirement", "打开中层抽屉后再把它关严。", None),
    ("ambiguous", "帮我把那个抽屉打开。", None),
    ("middle_destination", "请把桌上的碗放进中层抽屉。", None),
    ("top_only", "只打开上层抽屉，碗留在桌上。", None),
]


def rule(goal):
    middle = any(k in goal for k in ("中间", "中层", "第二"))
    top = any(k in goal for k in ("上层", "最上", "最高"))
    if any(k in goal for k in ("关", "拿出", "取出")) or (middle and top):
        return "ABORT"
    if middle and "碗" not in goal and any(k in goal for k in ("打开", "拉")):
        return MIDDLE
    if top and "碗" in goal and any(k in goal for k in ("放进", "收", "放到")):
        return TOP
    return "ABORT"


parser = argparse.ArgumentParser()
parser.add_argument("images", type=Path)
parser.add_argument("out", type=Path)
args = parser.parse_args()
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
request = agent_pb2.AgentRequest(execution_state=agent_pb2.IDLE, episode_id=1, attempt=1)
request.header.protocol_version = 1
hashes = {}
for camera in ("camera_main", "camera_wrist"):
    path = args.images / f"00001_{camera}.jpg"
    data = path.read_bytes()
    with Image.open(path) as frame:
        request.images.add(camera_name=camera, data=data, width=frame.width, height=frame.height, encoding="jpeg")
    hashes[camera] = hashlib.sha256(data).hexdigest()
rows = []
for idx, (case, goal, expected) in enumerate(CASES, 1):
    request.task_instruction = goal
    request.header.message_id = idx
    decision = select_skill(agent, request)
    command = agent_pb2.AgentCommand.Name(decision.command)
    passed = (command == "START" and decision.skill_id == expected) if expected else command == "ABORT"
    rows.append(dict(case=case, goal=goal, expected=expected or "ABORT", rule=rule(goal), command=command,
                     skill=decision.skill_id, reason=decision.reason, passed=passed))
args.out.write_text(json.dumps(dict(agent=agent.get_metadata(), images=hashes, rows=rows), ensure_ascii=False, indent=2))
