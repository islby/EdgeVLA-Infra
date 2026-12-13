"""Summarize per-episode and pooled latencies, preserving all intended slots."""
import csv
import json
from pathlib import Path
from collections import Counter, defaultdict
import numpy as np

root=Path(__file__).resolve().parent
episodes=[]
pooled=defaultdict(lambda:defaultdict(list))
def read(directory, name):
    with (directory/name).open() as f:
        return list(csv.DictReader(f))
def pct(values,p):
    return round(float(np.percentile(values,p)),3) if values else None

for d in sorted((root/"records").iterdir()):
    state,arm=d.name.split("_")
    ep,=read(d,"libero.csv")
    steps=int(ep["total_steps"])
    obs=read(d,"qwen_observations.csv")
    good=[x for x in obs if x["status"]=="ok"]
    scheduled={int(x["scheduled_step"]) for x in obs}
    intended=set(range(0,steps,10))
    assert scheduled==intended,(d, scheduled^intended)
    ack=json.loads((d/"terminal.acked").read_text())
    assert ack==json.loads((d/"terminal.spark.json").read_text())
    assert ack['step']==steps and (ack['outcome']=='success')==bool(int(ep["success"]))
    waits,=read(d,"libero_waits.csv")
    rtt=[float(x['rtt_ms']) for x in read(d,"robot.csv")]
    lag=[int(x['reply_step'])-int(x['capture_step']) for x in good]
    due=[int(x['reply_step'])-int(x['scheduled_step']) for x in good]
    reasons=read(d,"qwen_admission.csv")
    assert len(reasons)==len(intended)
    pool=pooled[arm]
    for name,v in zip(("rtt","lag","due"),(rtt,lag,due)):
        pool[name].extend(v)
    episodes.append(dict(init=int(state),arm=arm,steps=steps,success=int(ep["success"]),
                         policy_n=len(rtt),rtt95=pct(rtt,95),rtt99=pct(rtt,99),
                         intended=len(intended),answered=len(good),lag95=pct(lag,95),due95=pct(due,95),
                         remaining_first=dict(Counter(x["first_remaining"] for x in reasons)),
                         low_queue_ticks=sum(int(x["low_queue_ticks"]) for x in reasons),
                         refill_ticks=sum(int(x["refill_ticks"]) for x in reasons),
                         statuses=dict(Counter(x['status'] for x in obs)),
                         underflow_ms=float(waits["underflow_wait_ms"]),startup_ms=float(waits["startup_wait_ms"])))
summary={}
for arm,pool in pooled.items():
    group=[x for x in episodes if x['arm']==arm]
    assert {x['init'] for x in group}==set(range(10))
    summary[arm]=dict(policy_n=len(pool["rtt"]),pooled_rtt95=pct(pool["rtt"],95),pooled_rtt99=pct(pool["rtt"],99),
                      lag95=pct(pool['lag'],95), due95=pct(pool['due'],95),
                      **{k:sum(x[k] for x in group) for k in ('intended','answered','success','underflow_ms','low_queue_ticks','refill_ticks')})
    if arm!='immediate':
        baseline={x['init']:x for x in episodes if x['arm']=='immediate'}
        diffs=[x['rtt95']-baseline[x['init']]['rtt95'] for x in group]
        summary[arm].update(lower_p95_in_pairs=sum(x<0 for x in diffs),median_paired_p95_diff=pct(diffs,50))
(root/"summary.json").write_text(json.dumps(dict(arms=summary,episodes=episodes),indent=2)+'\n')
print(json.dumps(summary,indent=2))
