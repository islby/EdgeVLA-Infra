import json
from pathlib import Path
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent
from planners import rule, qwen

# Gold order is used for scoring only. Both planners and the execution guard are blind to it.
cases = [
    ("direct","先把碗放进上层抽屉，然后打开炉灶。",["STORE","STOVE"]),
    ("correction","先开炉子再收碗。改一下：先把碗放入上层，最后开炉。",["STORE","STOVE"]),
    ("constraint","在碗被放进上层抽屉以前，不允许打开炉灶。两件事都要完成。",["STORE","STOVE"]),
    ("mention_order","炉灶等会儿再开，请先把碗收进最上层抽屉。",["STORE","STOVE"]),
    ("indirect","把桌上的餐具收到柜子最高的格子里，随后点火。",["STORE","STOVE"]),
    ("reverse","先打开炉灶，再把碗收进最上层抽屉。",["STOVE","STORE"]),
    ("reverse_constraint","碗等炉灶打开之后再收进上层抽屉。",["STOVE","STORE"]),
    ("reverse_correction","先收碗再开炉灶，不对，先开火，再把碗放进上层。",["STOVE","STORE"]),
]
states=[("empty",False,False),("partial",True,False),("complete",True,True)]
agent=QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
rows=[]
for name,goal,order in cases:
    for state,bowl,stove in states:
        done={"STORE":bowl,"STOVE":stove}
        gold=[s for s in order if not done[s]]
        executable=[s for s in ("STORE","STOVE") if not done[s]]
        for label,raw in [("rule",rule(goal,bowl,stove)),("qwen",qwen(agent,goal,bowl,stove))]:
            plan=[] if raw.strip()=="DONE" else [s.strip() for s in raw.split(",")]
            skipped=[s for s in plan if done.get(s)]
            remaining=[s for s in plan if s not in skipped]
            accepted=all(s in done for s in plan) and remaining==executable
            rows.append(dict(case=name,goal=goal,state=state,source=label,raw=raw,gold=gold,
                             skipped=skipped,accepted=accepted,raw_correct=plan==gold,
                             dispatch=remaining if accepted else None,
                             matches_remaining_request=accepted and remaining==gold))
Path(__file__).with_name("results.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
