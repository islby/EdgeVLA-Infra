from pathlib import Path
import json, random, hashlib
from unittest.mock import patch
import cv2
from edgevla_client.scripts.evaluate_drawer_agent import AGENTS,STATE_QUESTION
out=Path(__file__).resolve().parent
cases=[(i,s) for i in range(6) for s in ('closed','open') if (out/f'init{i}_{s}.jpg').exists()]
random.Random(1607).shuffle(cases)
agent=AGENTS['qwen'](revision='66285546d2b821cf421d4f5eb2576359d3770cd3',device='cuda')
agent.load()
orig=agent.model.generate
def trace(**kw):
    row['vision_tokens']=int((kw['input_ids']==agent.model.config.image_token_id).sum())
    return orig(**kw)
rows=[]
report=dict(agent=agent.get_metadata(), task='drawer-state', view='oblique main 768',control_init=0,new_inits=list(range(1,6)),rows=rows)
with patch.object(agent.model,'generate',side_effect=trace):
    for i,expected in cases:
        path=out/f'init{i}_{expected}.jpg'
        image=cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
        row=dict(init=i,expected=expected,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        raw,prompt=agent.answer(STATE_QUESTION,{'camera_main':image})
        row.update(raw=raw,prompt=prompt,passed=raw.strip().lower()==expected)
        rows.append(row)
        print(i,expected,repr(raw),row['passed'],row['vision_tokens'],flush=True)
        (out/'qwen.json').write_text(json.dumps(report,indent=2)+'\n')
