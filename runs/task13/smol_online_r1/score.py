"""Per-episode comparisons and pooled percentiles use different weighting."""
import json
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
records = json.loads((root/'records.json').read_text())


def percentiles(values):
    return dict(zip(('p50','p95','p99'),np.percentile(values,[50,95,99]).round(3).tolist()))


groups = {}
for backend in ('base','plain'):
    for gate in ('immediate','idle'):
        rows = sorted((r for r in records if r['backend']==backend and r['gate']==gate),
                      key=lambda r:r['init'])
        assert [r['init'] for r in rows]==list(range(10))
        rtts = [[float(x['rtt_ms']) for x in r['robot']] for r in rows]
        obs = [x for r in rows for x in r['vision']]
        ok = [x for x in obs if x['status']=='ok']
        groups[backend+'_'+gate] = dict(
            success_ids=[r['init'] for r in rows if int(r['episode']['success'])],
            requests=sum(map(len,rtts)), pooled=percentiles([v for vs in rtts for v in vs]),
            per_init=[percentiles(vs) for vs in rtts],
            underflow_ms=sum(float(r['waits']['underflow_wait_ms']) for r in rows),
            startup_ms=percentiles([float(r['waits']['startup_wait_ms']) for r in rows]),
            intended=len(obs), answered=len(ok),
            qwen_ms=percentiles([float(x['rtt_ms']) for x in ok]),
            lag=percentiles([int(x['reply_step'])-int(x['capture_step']) for x in ok]),
            due=percentiles([int(x['reply_step'])-int(x['scheduled_step']) for x in ok]))
pairs = {}
for a,b in [('base_immediate','plain_immediate'),('base_idle','plain_idle'),
            ('base_immediate','base_idle'),('plain_immediate','plain_idle')]:
    delta = [y['p95']-x['p95'] for x,y in zip(groups[a]['per_init'],groups[b]['per_init'])]
    pairs[a+' to '+b] = dict(lower_p95=sum(d<0 for d in delta),median_delta_ms=float(np.median(delta)))
report = dict(groups=groups,paired=pairs)
(root/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(pairs)
