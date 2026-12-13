from pathlib import Path
import json
import numpy as np

root = Path(__file__).resolve().parent
gates = json.loads((root/'gate.json').read_text())
timings = json.loads((root/'timing.json').read_text())
results = {}
for mode in ('base','reuse','plain','projected'):
    rows = [r for r in timings if r['mode']==mode]
    assert [r['cycle'] for r in rows]==list(range(4))
    assert all(len(r['ms'])==40 for r in rows)
    values = np.array([r['ms'] for r in rows])
    entry = dict(zip(('p50','p95','p99'),np.percentile(values,[50,95,99]).tolist()))
    entry['round_p50'] = np.median(values,axis=1).tolist()
    entry['torch_peak_mib'] = max(r['peak_torch_bytes'] for r in rows)/2**20
    if mode in gates:
        errors = gates[mode]
        assert len(errors)==40
        for key in ('full_rel','full_max','final_max','velocity_max'):
            entry[key] = max(r[key] for r in errors)
        entry['failed_steps'] = [i*4 for i,r in enumerate(errors)
                                 if not (r['full_rel']<=0.01 and r['final_max']<=0.02)]
    results[mode] = entry
print(json.dumps(results,indent=2))
(root/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
