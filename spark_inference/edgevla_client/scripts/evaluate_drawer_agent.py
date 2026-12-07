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


def evaluate_pair(agent: QwenVLAgent, pair: Path, task="skill", view="both"):
    rows = []
    for name in ("sample_a", "sample_b"):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--agent", choices=AGENTS, default="qwen")
    parser.add_argument("--revision", help="Hugging Face revision (default: current main)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--task", choices=("skill", "drawer-state"), default="skill")
    parser.add_argument("--view", choices=VIEWS, default="both")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Report already exists: {args.output}")
    agent = AGENTS[args.agent](revision=args.revision, device=args.device)
    agent.load()
    metadata = agent.get_metadata()
    print(f"Loaded {metadata['model']} @ {metadata['revision']}", flush=True)
    rows = evaluate_pair(agent, args.pair, args.task, args.view)
    passed = all(row["passed"] for row in rows)
    report = {"agent": metadata, "pair": str(args.pair), "task": args.task, "view": args.view,
              "candidates": STATES if args.task == "drawer-state" else SKILLS,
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
        expected = row["expected_state"] if args.task == "drawer-state" else row["expected_skill"]
        print(f"{row['sample']} raw={row['raw_output']!r} expected={expected} "
              f"decision_ms={row['decision_ms']:.1f} passed={row['passed']}")
    print(f"Report: {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
