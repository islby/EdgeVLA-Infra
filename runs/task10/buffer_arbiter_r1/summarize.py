"""Pool matching runs and retain block-level percentile estimates."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
def summarize(runs):
    ps = [v for r in runs for v in r["policy"]]
    vs = [v for r in runs for v in r["vision"]]
    def pct(values):
        return dict(zip(("p50","p95","p99"), np.round(np.percentile(values,[50,95,99]),3))) if values else None
    return dict(policy_count=len(ps), vision_count=len(vs), rtt_ms=pct([v["rtt_ms"] for v in ps]),
                pipeline_ms=pct([v["pipeline_ms"] for v in ps]),
                underflows=sum(r["empty_periods"] for r in runs),underflow_ms=sum(r["underflow_ms"] for r in runs),
                startup_ms=[round(r["startup_ms"],2) for r in runs],
                lag_steps=pct([v["reply"]-v["capture"] for v in vs]),
                defer_steps=pct([v["dispatch"]-v["capture"] for v in vs]))
out = {}
for mode in ("off","immediate","buffer"):
    runs = [json.loads((root/"records"/f"{i}_{mode}.json").read_text()) for i in (1,2,3)]
    for r in runs:
        assert [v["index"] for v in r["policy"]] == list(range(1,41))
        assert [v["capture"] for v in r["vision"]] == ([] if mode=="off" else list(range(0,160,10)))
    out[mode] = dict(pooled=summarize(runs), blocks=[summarize([r]) for r in runs])
print(json.dumps(out,indent=2))
