"""Offline, scripted two-turn language evaluation. No actuator commands are sent."""
import json
import runpy
from pathlib import Path
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent

root = Path(__file__).resolve().parent
M = "open_middle_drawer"
T = "open_top_drawer_and_put_bowl_inside"
# The supplied follow-up is delivered only when the system asks.
cases = [
    ("把中层抽屉打开。", None, M),
    ("把碗收进最上层抽屉。", None, T),
    ("把杯子放进柜子里。", None, "ABORT"),
    ("把它关上。", None, "ABORT"),
    ("帮我打开那个抽屉。", "中间那层，只拉开就行。", M),
    ("帮我打开那个抽屉。", "最上面的，但别动桌上的碗。", "ABORT"),
    ("把碗收进抽屉。", "最高的那个格子。", T),
    ("把碗收进抽屉。", "我说的是中间那个抽屉。", "ABORT"),
    ("帮我收拾一下。", "把桌上的碗放到最上面。", T),
    ("帮我收拾一下。", "只要打开中层。", M),
    ("把碗放进中层，不对，放到最上层。", None, T),
    ("别开上层，我只要中间的抽屉拉出来。", None, M),
]
rule = runpy.run_path(str(root/"baseline.py"))["rule"]
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
prompt = f"""根据用户原话选择技能。{M} 只打开中层；{T} 打开上层并把碗放进去。听从用户最后的更正。目标明确但无法完成则 ABORT；如果信息不足且一次追问可以解决，回复 ASK | 一句中文追问。否则只返回技能 ID 或 ABORT。"""
rows = []
for goal, follow, expected in cases:
    for system in ("rule", "rule_ask", "qwen"):
        if system == "qwen":
            first, _ = agent.answer_text(prompt+"\n用户："+goal)
        else:
            first = rule(goal)
            if system == "rule_ask" and first == "ABORT" and not any(x in goal for x in ("杯","关","中层","上层")):
                first = "ASK | 请说明目标抽屉和需要执行的动作。"
        asked = first.split("|")[0].strip() == "ASK"
        final = first.strip()
        if asked and follow is not None:
            if system == "qwen":
                final, _ = agent.answer_text(prompt+"\n用户："+goal+"\n助手："+first+"\n用户："+follow+"\n现在只回复技能 ID 或 ABORT。")
            else:
                final = rule(goal+follow)
        rows.append(dict(system=system, goal=goal, followup=follow if asked else None, first=first,
                         final=final.strip(), expected=expected, asked=asked,
                         premature=follow is not None and first.strip() in (M,T),
                         correct=final.strip()==expected and (follow is None or asked)))
(root/"results.json").write_text(json.dumps(dict(agent=agent.get_metadata(), cases=cases, rows=rows), ensure_ascii=False,indent=2))
