"""Replay the Task 8 drawer pair and score both decisions after inference."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2

from edgevla_client.agents.qwen_vl_agent import QwenVLAgent
from edgevla_client.agents.robobrain_agent import RoboBrainAgent
from edgevla_client.transport.protocol_codec import ProtocolCodec

AGENTS = {"qwen": QwenVLAgent, "robobrain": RoboBrainAgent}
SKILLS = ("open_middle_drawer", "place_black_bowl_in_middle_drawer")


CABINET_BOX_XYXY = (112, 80, 256, 224)
VIEWS = {"main": ("camera_main",), "main-crop": ("camera_main",), "wrist": ("camera_wrist",), "both": ("camera_main", "camera_wrist")}
STATES = ("open", "closed", "uncertain")
STATE_QUESTION = ("Is the cabinet's middle drawer currently open or closed? "
                  "Answer exactly one word: open, closed, or uncertain.")


def load_views(pair, name, view):
    path = pair / name / "observation.pb"
    obs = ProtocolCodec.decode_observation(path.read_bytes())
    if obs is None:
        raise ValueError(f"Invalid observation: {path}")
    images = {camera: obs.images[camera] for camera in VIEWS[view]}
    if view == "main-crop":
        image = images["camera_main"]
        if image.shape[:2] != (256, 256):
            raise ValueError("The drawer_pair_r2 cabinet crop requires a 256x256 main view")
        x0, y0, x1, y1 = CABINET_BOX_XYXY
        images["camera_main"] = cv2.resize(image[y0:y1, x0:x1], (256, 256),
                                           interpolation=cv2.INTER_LINEAR)
    return obs, images


def evaluate_pair(agent: QwenVLAgent, pair: Path, task="skill", view="both"):
    rows = []
    for name in ("sample_a", "sample_b"):
        obs, images = load_views(pair, name, view)
        row = {"sample": name, "goal": obs.task_instruction}
        start = perf_counter_ns()
        if task == "drawer-state":
            raw, prompt = agent.answer(STATE_QUESTION, images)
            label = raw.strip().lower()
            row.update(prompt=prompt, raw_output=raw, predicted_state=label if label in STATES else None)
        else:
            decision = agent.decide(obs.task_instruction, images, SKILLS)
            row.update(prompt=decision.prompt, raw_output=decision.raw_output, skill_id=decision.skill_id)
        row["decision_ms"] = (perf_counter_ns() - start) / 1e6
        rows.append(row)

    manifest = json.loads((pair / "manifest.json").read_text())
    labels = {entry["sample"]: entry for entry in manifest["samples"]}
    for row in rows:
        if row["goal"] != manifest["agent_goal"]:
            raise ValueError(f"Goal mismatch in {row['sample']}")
        entry = labels[row["sample"]]
        if task == "drawer-state":
            row["expected_state"] = entry["drawer"]
            row["passed"] = row["predicted_state"] == row["expected_state"]
        else:
            row["expected_skill"] = entry["expected_skill"]
            row["passed"] = row["skill_id"] == row["expected_skill"]
    return rows


def compare_drawers(agent, pair):
    question = "Which image shows a drawer pulled farther out from the cabinet? Answer only A or B."
    names = ("sample_a", "sample_b")
    crops = {name: load_views(pair, name, "main-crop")[1]["camera_main"] for name in names}
    rows = []
    for first, second in (names, names[::-1]):
        start = perf_counter_ns()
        raw, prompt = agent.answer_images(question, [("A", crops[first]), ("B", crops[second])])
        elapsed = (perf_counter_ns() - start) / 1e6
        letter = raw.strip().upper().rstrip(".!?").strip()
        rows.append({"order": {"A": first, "B": second}, "prompt": prompt, "raw_output": raw,
                     "predicted_letter": letter if letter in ("A", "B") else None, "decision_ms": elapsed})

    manifest = json.loads((pair / "manifest.json").read_text())
    states = {entry["sample"]: entry["drawer"] for entry in manifest["samples"]}
    if {states[name] for name in names} != {"closed", "open"}:
        raise ValueError("Drawer comparison requires one closed and one open sample")
    for row in rows:
        expected = next(letter for letter, name in row["order"].items() if states[name] == "open")
        row.update(expected_letter=expected, passed=row["predicted_letter"] == expected)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", choices=AGENTS, default="qwen")
    parser.add_argument("--revision", help="Hugging Face revision (default: current main)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task", choices=("skill", "drawer-state", "drawer-compare"), default="skill")
    parser.add_argument("--view", choices=VIEWS)
    args = parser.parse_args()
    comparison = args.task == "drawer-compare"
    if args.view is None:
        args.view = "main-crop" if comparison else "both"
    if comparison and args.view != "main-crop":
        parser.error("drawer-compare requires --view main-crop")
    if args.output.exists():
        parser.error(f"Report already exists: {args.output}")
    agent = AGENTS[args.agent](revision=args.revision, device=args.device)
    agent.load()
    metadata = agent.get_metadata()
    print(f"Loaded {metadata['model']} @ {metadata['revision']}", flush=True)
    if comparison:
        rows = compare_drawers(agent, args.pair)
        candidates = ("A", "B")
    else:
        rows = evaluate_pair(agent, args.pair, args.task, args.view)
        candidates = STATES if args.task == "drawer-state" else SKILLS
    passed = all(row["passed"] for row in rows)
    report = {"agent": metadata, "pair": str(args.pair), "task": args.task, "view": args.view,
              "candidates": candidates,
              "timing": "response wall time including preprocessing, generation and text decoding; no warmup",
              "results": rows, "passed": passed}
    if args.view == "main-crop":
        report["crop"] = {"camera": "camera_main", "box_xyxy_exclusive": CABINET_BOX_XYXY,
                          "output_size": [256, 256], "interpolation": "bilinear"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for row in rows:
        if comparison:
            sample, expected = row["order"], row["expected_letter"]
        else:
            sample = row["sample"]
            expected = row["expected_state"] if args.task == "drawer-state" else row["expected_skill"]
        print(f"{sample} raw={row['raw_output']!r} expected={expected} "
              f"decision_ms={row['decision_ms']:.1f} passed={row['passed']}")
    print(f"Report: {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
