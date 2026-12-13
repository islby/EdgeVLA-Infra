"""Create paired configs from one audited template and the frozen selection rule."""
import argparse
import json
from pathlib import Path

import yaml

parser = argparse.ArgumentParser()
parser.add_argument("job", type=Path)
parser.add_argument("baseline", type=Path)
parser.add_argument("sweep", type=Path)
args = parser.parse_args()
stats = json.loads(args.sweep.read_text())
eligible = [k for k in ("both4","both6","both8") if stats[k]["n_vision"]==48 and stats[k]["underflow"]==0]
lowest = min(stats[k]["rtt95"] for k in eligible)
chosen = min((k for k in eligible if stats[k]["rtt95"]<=lowest*1.05),
             key=lambda k: (stats[k]["lag95"],int(k[-1])))
cfg = yaml.safe_load(args.baseline.read_text())
cfg['metrics']['directory'] = str(args.job/"runs")
net = cfg['transport']
net['ipc'] = {k: 'ipc://'+str(args.job/Path(v).name) for k,v in net['ipc'].items()}
net['spark'].update(port=37351, ready_port=37350)
cfg['experiment']['name'] = 'server'
(args.job/"server.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
order = []
arms = ['immediate','idle',chosen]
for state in range(10):
    for arm in arms[state%3:] + arms[:state%3]:
        name = f'{state}_{arm}'
        cfg['experiment']['name'] = name
        cfg['libero'].update(init_state_id=state, qwen_min_actions=int(chosen[-1]) if arm==chosen else 0,
                             qwen_defer_during_refill=arm!='immediate')
        (args.job/(name+'.yaml')).write_text(yaml.safe_dump(cfg, allow_unicode=True))
        order.append(name)
(args.job/"order.txt").write_text('\n'.join(order)+'\n')
print(chosen)
