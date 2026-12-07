import gc,json
from pathlib import Path
from unittest.mock import patch
import cv2,torch
from edgevla_client.scripts.evaluate_drawer_agent import AGENTS,STATE_QUESTION
out=Path(__file__).resolve().parent
for name,revision in [('qwen','66285546d2b821cf421d4f5eb2576359d3770cd3'),('robobrain','54d322666350067683663dade84f5b074c9100a3')]:
    agent=AGENTS[name](revision=revision,device='cuda')
    agent.load()
    original=agent.model.generate
    rows=[]
    def trace(**kwargs):
        row['grid']=kwargs['image_grid_thw'].tolist()
        row['vision_tokens']=int((kwargs['input_ids']==agent.model.config.image_token_id).sum())
        return original(**kwargs)
    with patch.object(agent.model,'generate',side_effect=trace):
        for condition in ('native256','upscaled768','native768'):
            for sample in ('sample_a','sample_b'):
                size=768 if condition=='native768' else 256
                img=cv2.cvtColor(cv2.imread(str(out/f'{sample}_{size}.jpg')),cv2.COLOR_BGR2RGB)
                if condition=='upscaled768':
                    img=cv2.resize(img,(768,768),interpolation=cv2.INTER_LINEAR)
                row={'condition':condition,'sample':sample}
                raw,prompt=agent.answer(STATE_QUESTION,{'camera_main':img})
                row.update(raw=raw,prompt=prompt)
                rows.append(row)
                print(name,condition,sample,row['vision_tokens'],repr(raw),flush=True)
                (out/f'{name}.json').write_text(json.dumps(dict(agent=agent.get_metadata(),results=rows),indent=2))
    del original,trace,agent
    gc.collect()
    torch.cuda.empty_cache()
