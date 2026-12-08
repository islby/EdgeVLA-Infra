"""Replay causal camera windows. The Spark input manifest contains no scoring fields."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent

QUESTION = """Goal: {goal}
Active skill: {skill}
Target: {target} drawer. The three images show this scene in chronological order, two seconds apart.
Judge progress toward this specific skill. Reaching for its handle or bowl, pulling the target drawer, or moving the bowl toward its destination counts as progress. Motion unrelated to the skill alone does not. If the target and gripper show sustained lack of useful progress, answer STALLED. If progressing or the visual evidence is inconclusive, answer CONTINUE. Output exactly one label."""
parser = argparse.ArgumentParser()
parser.add_argument("directory", type=Path)
args = parser.parse_args()
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
rows = []
for case in json.loads((args.directory/"inputs.json").read_text()):
    views = []
    for name, file in zip(("earliest", "middle", "latest"), case["files"]):
        with Image.open(args.directory/file) as img:
            views.append((name, np.asarray(img.convert("RGB"))))
    start = time.monotonic()
    raw, _ = agent.answer_images(QUESTION.format(**case), views)
    rows.append(dict(id=case["id"], raw=raw, seconds=time.monotonic()-start))
(args.directory/"outputs.json").write_text(json.dumps(dict(agent=agent.get_metadata(), rows=rows), indent=2))
