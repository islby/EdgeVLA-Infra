"""Run from the Spark package environment. Gold labels are only used for scoring."""
import json
from pathlib import Path

from edgevla_client.agents.qwen_vl_agent import QwenVLAgent
from planners import qwen, rule

root = Path(__file__).parent
cases = json.loads((root / "cases.json").read_text())
forward = ["STORE", "STOVE"]
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
rows = []
for case, goal, order in cases:
    for state, bowl, stove in [("empty", False, False), ("partial", True, False), ("complete", True, True)]:
        done = {"STORE": bowl, "STOVE": stove}
        allowed = [s for s in forward if not done[s]]
        expected = allowed if order == "forward" else allowed[::-1]
        for source, raw in [("rule", rule(goal, bowl, stove)), ("qwen", qwen(agent, goal, bowl, stove))]:
            proposed = [] if raw.strip() == "DONE" else [s.strip() for s in raw.split(",")]
            skipped = [s for s in proposed if done.get(s)]
            remaining = [s for s in proposed if s not in skipped]
            accepted = remaining == allowed and all(s in done for s in proposed)
            rows.append(dict(case=case, state=state, source=source, raw=raw, expected=expected,
                             supported=allowed == expected, raw_correct=proposed == expected,
                             skipped=skipped, accepted=accepted, dispatch=remaining if accepted else None,
                             correct_dispatch=accepted and remaining == expected))
(root / "results.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False))
