"""Replay the Task 8 drawer pair and score both decisions after inference."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

from edgevla_client.agents.base_agent import BaseAgent
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent
from edgevla_client.transport.protocol_codec import ProtocolCodec

SKILLS = ("open_middle_drawer", "place_black_bowl_in_middle_drawer")


def evaluate_pair(agent: BaseAgent, pair: Path):
    rows = []
    for name in ("sample_a", "sample_b"):
        path = pair / name / "observation.pb"
        obs = ProtocolCodec.decode_observation(path.read_bytes())
        if obs is None:
            raise ValueError(f"Invalid observation: {path}")
        start = perf_counter_ns()
        decision = agent.decide(obs.task_instruction, obs.images, SKILLS)
        elapsed_ms = (perf_counter_ns() - start) / 1e6
        rows.append({"sample": name, "goal": obs.task_instruction, "prompt": decision.prompt,
                     "raw_output": decision.raw_output,
                     "skill_id": decision.skill_id, "decision_ms": elapsed_ms})

    manifest = json.loads((pair / "manifest.json").read_text())
    expected = {entry["sample"]: entry["expected_skill"] for entry in manifest["samples"]}
    for row in rows:
        if row["goal"] != manifest["agent_goal"]:
            raise ValueError(f"Goal mismatch in {row['sample']}")
        row["expected_skill"] = expected[row["sample"]]
        row["passed"] = row["skill_id"] == row["expected_skill"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", help="Hugging Face revision (default: current main)")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Report already exists: {args.output}")
    agent = QwenVLAgent(revision=args.revision, device=args.device)
    agent.load()
    metadata = agent.get_metadata()
    print(f"Loaded {metadata['model']} @ {metadata['revision']}", flush=True)
    rows = evaluate_pair(agent, args.pair)
    passed = all(row["passed"] for row in rows)
    report = {"agent": metadata, "pair": str(args.pair), "candidates": SKILLS,
              "timing": "decide() wall time including preprocessing, generation and text decoding; no warmup",
              "results": rows, "passed": passed}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    for row in rows:
        print(f"{row['sample']} raw={row['raw_output']!r} expected={row['expected_skill']} "
              f"decision_ms={row['decision_ms']:.1f} passed={row['passed']}")
    print(f"Report: {args.output}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
