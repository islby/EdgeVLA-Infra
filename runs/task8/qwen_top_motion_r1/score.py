"""Score endpoint extension. Exclude intermediate displacement from binary scoring."""
import json
from pathlib import Path

root = Path(__file__).resolve().parent
ref = json.loads((root.parent/"qwen_stall_replay_r1/scoring.json").read_text())
out = json.loads((root/"outputs.json").read_text())
answers = {r["id"]: r["raw"].strip().upper().rstrip(".") for r in out["rows"]}
rows = []
for r in ref:
    if r["trajectory"] == "middle":
        continue
    mm = 1000*(r["qpos_m"][0]-r["qpos_m"][-1])
    expected = "MOVED" if mm >= 10 else "UNCHANGED" if abs(mm) <= 2 else "EXCLUDED"
    rows.append(dict(trajectory=r["trajectory"],step=r["step"],extension_change_mm=round(mm,3),
                     expected=expected,answer=answers[r["id"]]))
assert len(rows) == len(answers)
print(json.dumps(rows,indent=2))
