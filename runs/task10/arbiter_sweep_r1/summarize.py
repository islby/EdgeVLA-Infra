import json
from pathlib import Path
import numpy as np
root=Path('runs/task10/arbiter_sweep_r1')
orig=Path('runs/task10/buffer_arbiter_r1/records/hashes.json')
assert json.loads((root/'records/hashes.json').read_text())==json.loads(orig.read_text())
stats={}
def q(x,p):
    return round(float(np.percentile(x,p)),3) if x else None
for m in ('off','immediate','idle','only8','both4','both6','both8'):
    blocks=[]
    for f in sorted((root/'records').glob(f'[123]_{m}.json')):
        b=json.loads(f.read_text())
        assert [r['index'] for r in b['policy']]==list(range(1,41))
        assert [r['capture'] for r in b['vision']]==([] if m=='off' else list(range(0,160,10)))
        blocks.append(b)
    if len(blocks)!=3: continue
    ps=[p['rtt_ms'] for b in blocks for p in b['policy']]
    vs=[v for b in blocks for v in b['vision']]
    stats[m]=dict(n_policy=len(ps),n_vision=len(vs),rtt95=q(ps,95),rtt99=q(ps,99),
                  block_p95=[q([p['rtt_ms'] for p in b['policy']],95) for b in blocks],
                  lag95=q([v['reply']-v['capture'] for v in vs],95),
                  deferred=sum(v['dispatch']>v['capture'] for v in vs),
                  during_refill=sum(v['refill_pending'] for v in vs),underflow=sum(b['underflow_ms'] for b in blocks))
for mode, summary in stats.items():
    if not summary['n_vision'] or 'idle' not in stats:
        continue
    matches = 0
    for block in range(1, 4):
        read = lambda arm: json.loads((root/'records'/f'{block}_{arm}.json').read_text())['vision']
        matches += sum(x['dispatch'] == y['dispatch'] for x,y in zip(read(mode),read('idle')))
    summary['dispatch_steps_matching_idle'] = matches
print(json.dumps(stats,indent=2))
if len(stats)==7:(root/'summary.json').write_text(json.dumps(stats,indent=2)+'\n')
