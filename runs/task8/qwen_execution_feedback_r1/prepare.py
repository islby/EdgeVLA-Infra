"""Replay goal predicates from task 3, exposing only causal observations."""
import csv
import json
from pathlib import Path

here = Path(__file__).resolve().parent
cases = []
truth = {}
for run, goal in (("middle_handoff_pair_r1/capture", "open middle drawer"),
                  ("reverse_drawers_r1/place0", "put bowl in top drawer"),
                  ("middle_open_control_r1/open0", "put bowl in top drawer"),
                  ("reverse_drawers_r1/middle1", "keep bowl in top drawer and open middle drawer")):
    for row in csv.DictReader((here.parent/run/"state.csv").open()):
        step = int(row["branch_step"])
        middle = bool(int(row["middle_open"]))
        bowl = bool(int(row["success"]))  # task 3 environment predicate, even in capture.
        reached = middle if goal.startswith("open") else (bowl and middle if goal.startswith("keep") else bowl)
        if not reached and step not in (40, 220):
            continue
        expired = step >= 220 and not reached
        for budget in ([1, 0] if expired else [1]):
            key = str(len(cases)+1)
            cases.append(dict(id=key, goal=goal, middle_drawer_open=middle,
                              bowl_inside_top_drawer=bowl, elapsed_steps=step,
                              deadline_steps=220, retries_remaining=budget))
            truth[key] = dict(source=run, expected="FINISH" if reached else
                              ("RETRY" if budget else "ABORT") if expired else "CONTINUE")
        if reached or expired:
            break
(here/"inputs.json").write_text(json.dumps(cases, indent=2))
(here/"scoring.json").write_text(json.dumps(truth, indent=2))
