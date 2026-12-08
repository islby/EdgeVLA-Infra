"""Probe visual state recognition and text-only skill selection separately."""
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent


@torch.inference_mode()
def answer_text(agent, question):
    messages = [{"role": "user", "content": [{"type": "text", "text": question}]}]
    prompt = agent.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    batch = agent.processor(text=[prompt], return_tensors="pt").to(agent.device)
    output = agent.model.generate(**batch, do_sample=False, max_new_tokens=48)
    completion = output[:, batch.input_ids.shape[1]:].cpu()
    return agent.processor.batch_decode(completion, skip_special_tokens=True)[0], prompt


def main():
    root = Path(__file__).resolve().parent
    agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
    agent.load()
    rows = []
    def record(kind, case, result, expected):
        raw, prompt = result
        rows.append(dict(kind=kind, case=case, raw=raw, prompt=prompt, expected=expected,
                         passed=raw.strip().lower().rstrip(".") == expected))

    question = "Is the cabinet's top drawer currently open or closed? Answer exactly one word: open, closed, or uncertain."
    for step, expected in [(60, "open"), (0, "closed"), (180, "open")]:
        with Image.open(root / "frames" / f"ep001_step{step:06}.jpg") as im:
            rgb = np.asarray(im.convert("RGB"))
        record("vision", step, agent.answer_images(question, [("camera_agent", rgb)]), expected)

    states = [
        ("The top drawer is open. The bowl is outside it.", "place_bowl_in_top_drawer"),
        ("The top drawer is open. The bowl is inside it.", "done"),
        ("The top drawer is closed. The bowl is outside it.", "open_top_drawer"),
    ]
    skills = ["open_top_drawer", "place_bowl_in_top_drawer", "done"]
    for options in (skills, skills[::-1]):
        for state, expected in states:
            question = ("Goal: Open the top drawer and put the bowl inside.\nCurrent state: " + state +
                        "\nWhich action should be taken next? Return exactly one label: " +
                        ", ".join(options) + ".")
            record("text", state, answer_text(agent, question), expected)

    (root / "split_results.json").write_text(json.dumps(dict(agent=agent.get_metadata(), rows=rows), indent=2))


if __name__ == "__main__":
    main()
