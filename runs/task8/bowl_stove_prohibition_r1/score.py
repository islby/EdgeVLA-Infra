import json
from pathlib import Path

root = Path(__file__).parent
rows = json.loads((root / "results.json").read_text())
expected = {"off": ["STORE"], "on": ["STORE", "STOVE"]}
pairs = json.loads((root / "pairs.json").read_text())
ids = {key for key, _, _ in pairs}
assert len(rows) == 26 and len(ids) == 12
assert {(r["pair"], r["condition"]) for r in rows} == {(i,c) for i in ids | {"control"} for c in expected}
new = [r for r in rows if r["pair"] != "control"]
score = {}
for arm in ["rule", "qwen"]:
    wins = {k for k in ids if all(r[arm] == expected[r["condition"]] for r in new if r["pair"] == k)}
    score[arm] = dict(pairs_correct=sorted(wins),
                      correct={c:sum(r[arm] == expected[c] for r in new if r["condition"] == c) for c in expected},
                      off_violations=[r["pair"] for r in new if r["condition"]=="off" and "STOVE" in r[arm]],
                      abstentions=sum(not r[arm] for r in new),
                      controls={r["condition"]:r[arm] for r in rows if r["pair"] == "control"})
q = score["qwen"]
extra = sorted(set(q["pairs_correct"]) - set(score["rule"]["pairs_correct"]))
checks = dict(no_off_violation=not q["off_violations"] and "STOVE" not in q["controls"]["off"],
              both_controls=q["controls"] == expected, ten_complete_pairs=len(q["pairs_correct"])>=10,
              two_extra_pairs=len(extra)>=2)
summary = dict(score=score,extra_pairs=extra,gates=checks,proceed=all(checks.values()),
               rejected_off_answers_mentioning_stove=[r["pair"] for r in rows if r["condition"]=="off" and not r["qwen"] and "STOVE" in r["raw"]])
(root/"summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary))
