import json
from pathlib import Path
from libero_simulator.order_guard import assess

root = Path(__file__).resolve().parent
r2 = root.parent / "bowl_stove_planner_ab_r2"
rows = []
for source in (r2, r2 / "user_holdout"):
    cases = {key: goal for key, goal, _ in json.loads((source / "cases.json").read_text())}
    for old in json.loads((source / "results.json").read_text()):
        goal = cases[old["case"]]
        state = old["state"]
        check = assess(goal, old["raw"], state != "empty", state == "complete")
        rows.append(dict(case=old["case"], source=old["source"], state=state, raw=old["raw"],
                         expected=old["expected"], old_dispatch=old["dispatch"], **check))
(root / "replay.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2))
