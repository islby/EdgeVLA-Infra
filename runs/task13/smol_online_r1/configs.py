"""Generate 4 balanced arms. Paths are relative to each machine's job directory."""
import argparse
from pathlib import Path
import yaml

parser = argparse.ArgumentParser()
parser.add_argument('job', type=Path)
args = parser.parse_args()
job = args.job.resolve()
cfg = yaml.safe_load(Path('config/closed_loop_qwen_agent.yaml').read_text())
cfg['libero'].update(show_gui=False, qwen_min_actions=0, qwen_defer_during_refill=False)
cfg['metrics']['directory'] = str(job/'runs')
cfg['transport']['spark'].update(port=38751,ready_port=38750)
cfg['transport']['ipc'] = {k:'ipc://'+str(job/Path(v).name) for k,v in cfg['transport']['ipc'].items()}
cfg['experiment']['name'] = 'server'
(job/'server.yaml').write_text(yaml.safe_dump(cfg,allow_unicode=True))
order = []
arms = ['base_immediate','plain_idle','base_idle','plain_immediate']
for state in range(10):
    shift = state%4
    for arm in arms[shift:] + arms[:shift]:
        name = f'{state}_{arm}'
        cfg['experiment']['name'] = name
        cfg['libero'].update(init_state_id=state, qwen_defer_during_refill=arm.endswith('_idle'))
        (job/(name+'.yaml')).write_text(yaml.safe_dump(cfg,allow_unicode=True))
        order.append(name)
(job/'order.txt').write_text('\n'.join(order)+'\n')
