import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent

root = Path(__file__).resolve().parent
files = sorted((root / "frames").glob("*.jpg"))
assert len(files) == 19
random.Random(0).shuffle(files)
question = "Is the cabinet's top drawer currently open or closed? Answer exactly one word: open, closed, or uncertain."
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
rows = []
for path in files:
    with Image.open(path) as image:
        rgb = np.asarray(image.convert("RGB"))
    start = time.perf_counter()
    raw, _ = agent.answer_images(question, [("camera_agent", rgb)])
    rows.append(dict(image=path.name, raw=raw, decision_ms=(time.perf_counter()-start)*1000))
(root / "state_replay.json").write_text(json.dumps(dict(agent=agent.get_metadata(), question=question, rows=rows), indent=2))
