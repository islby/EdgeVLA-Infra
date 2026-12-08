import csv
import json
from pathlib import Path

root = Path(__file__).resolve().parent
trace = root.parent / "top_drawer_reset_pair_r1/project/settled/top_drawer_trace.csv"
with trace.open() as f:
    states = {int(row["step"]): row for row in csv.DictReader(f)}
results = []
for row in json.loads((root / "predictions.json").read_text())["rows"]:
    step = int(Path(row["image"]).stem.split("step")[-1])
    state = states[step]
    expected = ("done" if int(state["bowl_in_top_drawer"]) else
                "place_bowl_in_top_drawer" if int(state["top_open"]) else "open_top_drawer")
    results.append((step, float(state["top_qpos_m"]), expected, row["raw"].strip()))
with (root / "scores.csv").open("w") as f:
    writer = csv.writer(f)
    writer.writerow(("step", "top_qpos_m", "expected", "predicted"))
    writer.writerows(sorted(results))
