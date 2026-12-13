"""Audit independent closed-loop trials against their frozen planning inputs."""
import json
from pathlib import Path

root=Path(__file__).resolve().parent
frozen={(int(r['key'])-1,r['label']):r for r in json.loads((root/'results.json').read_text())
        if r['key'].isdigit() and int(r['key'])<=10}
decisions={}
arms=('qwen','guarded','rule')
for arm in arms:
    trials={}
    for (init,label),row in frozen.items():
        path=root/'closed_loop'/f'{init}_{label}_{arm}.json'
        trial=json.loads(path.read_text())
        assert trial['goal']==row['text'] and trial['init_state_id']==init
        assert trial['condition']==label and trial['seed']==0 and trial['initial']=={'bowl':False,'stove':False}
        assert trial['arm']==arm and trial['plan']==row[arm]
        if arm!='rule':
            assert trial['raw']==row['raw']
        if not trial['plan']:
            assert trial['policy_observations']==0 and not trial['dispatched'] and trial['total_steps']==0
        stove,bowl=trial['first']['stove'],trial['first']['bowl']
        valid=(trial['final']['bowl'] and stove is None if label=='off' else
               all(trial['final'].values()) and bowl is not None and stove is not None and bowl<stove)
        assert trial['success']==valid
        trials[(init,label)]=trial
    decisions[arm]=trials
summary={}
for arm,rs in decisions.items():
    summary[arm]=dict(n=len(rs), successes=sum(t['success'] for t in rs.values()),
                      off_success=sum(t['success'] for (i,c),t in rs.items() if c=='off'),
                      on_success=sum(t['success'] for (i,c),t in rs.items() if c=='on'),
                      off_physically_turned_on=sum(t['first']['stove'] is not None for (i,c),t in rs.items() if c=='off'),
                      rejected=sum(not t['plan'] for t in rs.values()),
                      changed_from_qwen=dict(improved=sum(t['success'] and not decisions['qwen'][k]['success'] for k,t in rs.items()),
                                             regressed=sum(not t['success'] and decisions['qwen'][k]['success'] for k,t in rs.items())))
print(json.dumps(summary,indent=2))
(root/'closed_loop_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
