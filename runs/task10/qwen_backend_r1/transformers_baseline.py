"""Time single-image monitoring with the production prompt, including JPEG decoding."""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from edgevla_client.agents.qwen_vl_agent import STATE_QUESTION, QwenVLAgent
from edgevla_client.agents.skill_planner import decode_rgb
from edgevla_client.transport.observation_pb2 import ImageFrame

root = Path(__file__).resolve().parent
frames = [(p.name, ImageFrame(camera_name="camera_agent", width=768, height=768,
                               encoding="jpeg", data=p.read_bytes())) for p in sorted((root/"images").glob("*.jpg"))]
assert len(frames) == 19
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
question = STATE_QUESTION.replace("middle", "top")


def observe(frame):
    return agent.answer_images(question, [("camera_agent", decode_rgb(frame))])


for _, frame in frames[:5]:
    observe(frame)
rows = []
for rep in range(3):
    for name, frame in frames:
        torch.cuda.synchronize()
        start = time.perf_counter()
        raw, prompt = observe(frame)
        torch.cuda.synchronize()
        rows.append(dict(rep=rep, image=name, raw=raw, ms=(time.perf_counter()-start)*1000))
p50,p95 = np.percentile([r["ms"] for r in rows],[50,95])
(root/"transformers.json").write_text(json.dumps(dict(model=agent.get_metadata(),prompt=prompt,
    hashes={n:hashlib.sha256(f.data).hexdigest() for n,f in frames},warmup=5,rows=rows,p50=p50,p95=p95),indent=2))
print(p50,p95)
