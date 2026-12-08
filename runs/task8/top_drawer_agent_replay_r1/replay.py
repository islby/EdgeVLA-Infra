"""Replay one successful episode independently per image. Labels stay with the scorer."""
import json
import random
import time
from pathlib import Path

import numpy as np
from PIL import Image
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent

root = Path(__file__).resolve().parent
goal = "Open the top drawer and put the bowl inside."
question = (f"Goal: {goal}\nLook at the top drawer and the bowl in the current image. "
            "Select the next skill. If the top drawer still needs opening, answer open_top_drawer. "
            "If it is open enough and the bowl still needs placing inside, answer place_bowl_in_top_drawer. "
            "If the bowl is already inside the top drawer, answer done. "
            "If you cannot tell from this view, answer uncertain. Return only the chosen label.")
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
files = sorted((root / "frames").glob("*.jpg"))
assert files
random.Random(0).shuffle(files)
rows = []
for f in files:
    with Image.open(f) as im:
        rgb = np.asarray(im.convert("RGB"))
    start = time.perf_counter()
    raw, _ = agent.answer_images(question, [("camera_agent", rgb)])
    rows.append(dict(image=f.name, raw=raw, ms=(time.perf_counter()-start)*1000))
(root / "predictions.json").write_text(json.dumps(dict(agent=agent.get_metadata(), question=question, rows=rows), indent=2))
