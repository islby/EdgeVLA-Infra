from pathlib import Path
import sys, hashlib, json, gc
from unittest.mock import patch
import numpy as np
import torch
from PIL import Image
from edgevla_client.scripts.evaluate_drawer_agent import AGENTS, STATE_QUESTION, load_views
out=Path(__file__).resolve().parent
pair=Path("../runs/task8/drawer_pair_oblique_r1")
cases={}
for key in ("image01","image02"):
    cases[key]=np.array(Image.open(out/f"{key}.jpg").convert("RGB").resize((256,256),Image.Resampling.BILINEAR))
for key in ("sample_a","sample_b"):
    _,images=load_views(pair,key,"main")
    cases[key]=images["camera_main"]
describe="What do you see in this image? Answer in one short sentence."
for name,revision in [("qwen","66285546d2b821cf421d4f5eb2576359d3770cd3"),("robobrain","54d322666350067683663dade84f5b074c9100a3")]:
    agent=AGENTS[name](revision=revision,device="cuda")
    agent.load()
    orig=agent.model.generate
    report=dict(agent=agent.get_metadata(), rows=[])
    def traced(**kw):
        pix=kw["pixel_values"].detach().cpu().float().contiguous()
        current.update(grid=kw["image_grid_thw"].tolist(),pixel_sha256=hashlib.sha256(pix.numpy().tobytes()).hexdigest(),vision_tokens=int((kw["input_ids"]==agent.model.config.image_token_id).sum()))
        return orig(**kw)
    with patch.object(agent.model,"generate",side_effect=traced):
        for key,img in cases.items():
            questions=[describe]
            if key.startswith("sample"):
                questions.extend([STATE_QUESTION,"Is there an empty tray sticking out toward the viewer, or are all three drawer fronts flush? Answer 'tray sticking out' or 'all flush'."])
            for question in questions:
                current=dict(input=key,question=question,rgb_sha256=hashlib.sha256(img.tobytes()).hexdigest())
                raw,prompt=agent.answer(question,{"camera_main":img})
                current.update(raw=raw,prompt=prompt)
                report["rows"].append(current)
                print(name,key,question[:14],repr(raw),current["vision_tokens"],flush=True)
                (out/f"{name}.json").write_text(json.dumps(report,indent=2)+"\n")
    del traced,orig,agent
    gc.collect()
    torch.cuda.empty_cache()
