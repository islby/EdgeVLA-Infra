import json
import random
import sys
from pathlib import Path

from guard import guarded_plan

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root.parent / "bowl_stove_planner_ab_r2"), str(root.parent / "bowl_stove_goal_ab_r1")]
from goals import rule_plan
from planners import qwen
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent

agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
cases = [(key, label, text) for key,on,off in json.loads((root/"cases.json").read_text())
         for label,text in (("on",on),("off",off))]
cases.extend([("unclear1","clarify","Store the bowl in the top drawer and do the usual thing with the stove."),
              ("unclear2","clarify","Put the bowl in the top drawer. I haven't decided whether the stove should be on.")])
random.Random(19).shuffle(cases)
rows = []
for key,label,text in cases:
    raw = qwen(agent,text,False,False)
    plan = [part.strip() for part in raw.split(",")]
    if plan not in (["STORE"], ["STORE","STOVE"]):
        plan = []
    rows.append(dict(key=key, label=label, text=text, raw=raw, qwen=plan,
                     guarded=guarded_plan(text,plan), rule=rule_plan(text)))
with (root/"results.json").open("x") as f:
    json.dump(rows,f,indent=2)
