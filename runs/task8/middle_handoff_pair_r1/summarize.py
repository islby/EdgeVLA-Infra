"""Summarize the archived per-step traces using the handle origin at handoff."""
import csv
import json
from math import dist
from pathlib import Path

root = Path(__file__).resolve().parent
handle = (0.02554895195154421, -0.14951098375772537, 1.088914985959659)
rows = []
for seed in (0, 1):
    for mode in ("direct", "retreat"):
        run = root / f"{mode}{seed}"
        with (run / "state.csv").open() as stream:
            trace = list(csv.DictReader(stream))
        with (run / "libero.csv").open() as stream:
            episode, = csv.DictReader(stream)
        assert len(trace) == int(episode["total_steps"]) + 1
        top = [float(row["top_qpos_m"]) for row in trace]
        distances = [dist(handle, [float(row[k]) for k in ("eef_x", "eef_y", "eef_z")])
                     for row in trace]
        rows.append(dict(seed=seed, mode=mode, steps=int(episode["total_steps"]),
                         success=int(episode["success"]), top_travel_mm=1000*(max(top)-min(top)),
                         closest_to_handoff_handle_cm=100*min(distances),
                         closest_step=distances.index(min(distances))))
print(json.dumps(rows, indent=2))
