"""Evaluate opening skill choices on paired native 768px camera_agent views."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2

from edgevla_client.agents.qwen_vl_agent import QwenVLAgent, STATE_QUESTION
from edgevla_client.scripts.evaluate_drawer_agent import SKILLS


DESCRIPTIONS = {SKILLS[0]: "Pull the closed drawer open.",
                SKILLS[1]: "Pick up the bowl and put it into the open drawer."}


def parse_letter(raw, candidates):
    answer = raw.strip()
    for letter, skill in zip("AB", candidates):
        if answer in (letter, f"{letter}.", f"{letter}. {DESCRIPTIONS[skill]}"):
            return skill
    return None


def evaluate(agent, image, goal, candidates, answer_format):
    views = {"camera_main": image}  # Text label of the validated oblique-camera prompt.
    raw, prompt = agent.answer(STATE_QUESTION, views)
    state = raw.strip().lower()
    row = {"state_prompt": prompt, "raw_state": raw, "raw_choice": None, "skill_id": None}
    if state in ("closed", "open"):
        question = (f"Goal: {goal}\nThe current middle drawer was observed to be {state}. "
                    "If it is closed, open it first. If it is already open, put the bowl inside. "
                    "Choose the next skill for this observation. Return exactly one ID:\n"
                    + "\n".join(candidates))
        if answer_format == "letter":
            question = (f"Goal: {goal} The bowl is still on the table. "
                        f"The middle drawer is {state}. Which action comes next?\n"
                        + "\n".join(f"{letter}. {DESCRIPTIONS[skill]}" for letter, skill in zip("AB", candidates))
                        + "\nAnswer only A or B.")
        text, choice_prompt = agent.answer(question, views)
        skill = text.strip()
        if answer_format == "letter":
            skill = parse_letter(text, candidates)
        row.update(raw_choice=text, choice_prompt=choice_prompt,
                   skill_id=skill if skill in candidates else None)
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--initial-states", type=int, nargs="+", default=[0, 1])
    parser.add_argument("--answer-format", choices=("id", "letter"), default="id")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Output file already exists")
    agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
    agent.load()
    goal = "Put the black bowl in the middle drawer of the cabinet."
    rows = []
    for init in args.initial_states:
        for state, expected in (("open", SKILLS[1]), ("closed", SKILLS[0])):
            path = args.images / f"init{init}_{state}.jpg"
            rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            for order in (SKILLS, SKILLS[::-1]):
                row = evaluate(agent, rgb, goal, order, args.answer_format)
                row.update(image=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                           candidates=order, expected=expected, passed=row["skill_id"] == expected)
                print(path.name, row["raw_state"], row["raw_choice"], row["passed"], flush=True)
                rows.append(row)
    with args.output.open("x") as stream:
        json.dump(dict(agent=agent.get_metadata(), goal=goal, answer_format=args.answer_format, results=rows), stream, indent=2)
    return 0 if all(r["passed"] for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
