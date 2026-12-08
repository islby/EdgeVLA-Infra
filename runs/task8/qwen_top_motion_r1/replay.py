"""Replay causal camera windows. The Spark input manifest contains no scoring fields."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent

QUESTION = """Look at the uppermost drawer immediately below the cabinet top. Compare the first and last images, using the middle image for context. Is the front of that specific drawer farther out of the cabinet in the last image? Ignore motion of the robot, bowl and other drawers. Answer exactly MOVED if it moved farther outward, UNCHANGED if its extension stayed approximately the same, or UNCERTAIN if you cannot tell."""
parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
args = parser.parse_args()
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
rows = []
for case in json.loads((args.directory/"inputs.json").read_text()):
    if case["target"] != "top":
        continue
    views = []
    for name, file in zip(("earliest", "middle", "latest"), case["files"]):
        with Image.open(args.directory/file) as img:
            views.append((name, np.asarray(img.convert("RGB"))))
    start = time.monotonic()
    raw, _ = agent.answer_images(QUESTION.format(**case), views)
    rows.append(dict(id=case["id"], raw=raw, seconds=time.monotonic()-start))
Path(__file__).with_name("outputs.json").write_text(json.dumps(dict(agent=agent.get_metadata(), rows=rows), indent=2))
