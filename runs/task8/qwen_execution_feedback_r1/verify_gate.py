"""Replay an Ubuntu-side decision guard for these three registered skill goals."""
import json
from pathlib import Path

required = {
    "open middle drawer": ("middle_drawer_open",),
    "put bowl in top drawer": ("bowl_inside_top_drawer",),
    "keep bowl in top drawer and open middle drawer": ("bowl_inside_top_drawer", "middle_drawer_open"),
}
rows = json.loads(Path(__file__).with_name("results.json").read_text())
for row in rows:
    if all(row[key] for key in required[row["goal"]]):
        permitted = "FINISH"
    elif row["elapsed_steps"] < row["deadline_steps"]:
        permitted = "CONTINUE"
    else:
        permitted = "RETRY" if row["retries_remaining"] else "ABORT"
    assert permitted == row["expected"], row
    print(row["id"], row["answer"], permitted)
