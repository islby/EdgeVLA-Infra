"""Flag a stall after two successive STALLED windows within one skill."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
scores = json.loads((root/"scoring.json").read_text())
answers = {r["id"]: r["raw"].strip().upper().rstrip(".") for r in json.loads((root/"outputs.json").read_text())["rows"]}
assert set(answers) == {r["id"] for r in scores}
summary = {}
for r in scores:
    trace = summary.setdefault(r["trajectory"], dict(raw_stalled_steps=[], invalid_steps=[], windows=0, first_alarm_step=None))
    trace["windows"] += 1
    label = answers[r["id"]]
    if label == "STALLED":
        if r["step"]-20 in trace["raw_stalled_steps"] and trace["first_alarm_step"] is None:
            trace["first_alarm_step"] = r["step"]
        trace["raw_stalled_steps"].append(r["step"])
    elif label != "CONTINUE":
        trace["invalid_steps"].append(r["step"])
print(json.dumps(summary, indent=2))
