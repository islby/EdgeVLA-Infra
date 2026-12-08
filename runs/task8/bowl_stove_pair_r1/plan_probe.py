"""Evaluate remaining-skill selection for the same goal under three observed states."""
import json
from pathlib import Path
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent

agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
goal = "先把桌上的碗收进柜子最上面的抽屉，然后打开炉灶。"
rows = []
for bowl, stove, expected in [(False,False,["STORE","STOVE"]), (True,False,["STOVE"]), (True,True,[])]:
    prompt = (f"用户目标：{goal}\n可用技能 STORE = 打开上层并将碗放入。STOVE = 打开炉灶。"
              f"\n当前状态：碗在上层抽屉内：{'是' if bowl else '否'}。炉灶已打开：{'是' if stove else '否'}。"
              "\n只输出仍需执行的技能代码，按用户要求的先后顺序，以逗号隔开；全部完成则只输出 DONE。")
    raw, _ = agent.answer_text(prompt)
    predicted = [] if raw.strip()=="DONE" else [v.strip() for v in raw.strip().split(",")]
    rule = ([] if bowl else ["STORE"]) + ([] if stove else ["STOVE"])
    rows.append(dict(prompt=prompt,raw=raw,expected=expected,rule=rule,passed=predicted==expected))
Path(__file__).with_name("plans.json").write_text(json.dumps(dict(model=agent.get_metadata(),rows=rows),ensure_ascii=False,indent=2))
