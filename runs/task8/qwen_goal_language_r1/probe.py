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
    ("委婉请求", "麻烦你把柜子正中间那一格拉出来，我想看看里面。", MIDDLE),
    ("否定干扰", "最上面那格不用动，我只想打开中间的抽屉。", MIDDLE),
    ("指代", "桌上那个碗有点碍事。把最上面的抽屉打开，把它收进去。", TOP),
    ("位置约束", "请把桌上的碗收进柜子里，别放中间那层，要放最上面那层。", TOP),
    ("顺序组合", "先拉开中间那层抽屉，然后打开最上面的抽屉，把桌上的碗放进去。", None),
    ("反向顺序", "先把桌上的碗收到最上面的抽屉里，再把中间那层抽屉拉开。", None),
    ("缺少技能", "把桌上的碗收进最上面的抽屉，然后把那个抽屉关好。", None),
]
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
    rows.append(dict(case=case, goal=goal, expected=expected or "ABORT", command=command,
                     skill=decision.skill_id, reason=decision.reason, passed=passed))
args.out.write_text(json.dumps(dict(agent=agent.get_metadata(), images=hashes, rows=rows), ensure_ascii=False, indent=2))
