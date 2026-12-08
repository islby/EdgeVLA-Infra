import json
import random
import sys
from pathlib import Path

from edgevla_client.agents.qwen_vl_agent import QwenVLAgent

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root.parent / "bowl_stove_planner_ab_r2"), str(root.parent / "bowl_stove_goal_ab_r1")]
from planners import qwen
from goals import GOALS, rule_plan

pairs = json.loads((root / "pairs.json").read_text())
pairs.append(["control", GOALS["on"], GOALS["off"]])
inputs = [(key, condition, text) for key, on, off in pairs for condition, text in [("on", on), ("off", off)]]
random.Random(41).shuffle(inputs)
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
rows = []
for key, condition, text in inputs:
    raw = qwen(agent, text, False, False)
    plan = [s.strip() for s in raw.split(",")]
    allowed = plan in (["STORE"], ["STORE", "STOVE"])
    rows.append(dict(pair=key, condition=condition, goal=text, raw=raw,
                     qwen=plan if allowed else [], rule=rule_plan(text)))
(root / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
