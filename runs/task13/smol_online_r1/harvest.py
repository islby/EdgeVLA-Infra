"""Compact per-episode evidence. Run after copying the Spark terminal_events directory."""
import argparse
import csv
import json
import yaml
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument('job', type=Path)
job = parser.parse_args().job
root = Path(__file__).resolve().parent
order = (job/'order.txt').read_text().splitlines()
active = [s.split()[1] for s in (job/'server.log').read_text().splitlines() if s.startswith('ACTIVE ')]
assert len(active) == len(order) == 40
records = []
for name, backend in zip(order, active):
    init, expected, gate = name.split('_')
    assert backend == expected
    directory = job/'runs'/name
    config = yaml.safe_load((directory/'config.libero.yaml').read_text())
    assert config['libero']['init_state_id'] == int(init)
    assert config['libero']['qwen_defer_during_refill'] == (gate == 'idle')
    assert config['libero']['seed'] == 0 and config['libero']['qwen_min_actions'] == 0
    assert config['timing']['action_hz'] == 10 and config['policy']['n_action_steps'] == 10

    def read(filename):
        path, = directory.rglob(filename+'.csv')
        with path.open() as stream:
            return list(csv.DictReader(stream))
    episode, = read('libero')
    waits, = read('libero_waits')
    decision, = read('agent_decisions')
    ack, = directory.glob('terminal_outbox/*.acked')
    event = json.loads(ack.read_text())
    assert event == json.loads((job/'terminal_events'/(ack.stem+'.json')).read_text())
    assert event['step'] == int(episode['total_steps'])
    assert (event['outcome']=='success') == bool(int(episode['success']))
    assert decision['skill_id'] == 'open_top_drawer_and_put_bowl_inside'
    assert waits['status'] == 'finished'
    observations = read('qwen_observations')
    scheduled = {int(r['scheduled_step']) for r in observations}
    assert scheduled == set(range(0,event['step'],10))
    assert len(scheduled)==len(observations)
    records.append(dict(init=int(init), backend=backend, gate=gate, terminal=event, waits=waits,
                        decision=decision, episode=episode, robot=read('robot'), vision=observations))
(root/'records.json').write_text(json.dumps(records,ensure_ascii=False,indent=1)+'\n')
