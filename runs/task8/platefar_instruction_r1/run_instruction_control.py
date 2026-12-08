"""Change the policy instruction only; log the plate predicate independently."""
import argparse
import csv
import sys
from pathlib import Path
from unittest.mock import patch

from edgevla_runtime import load_runtime_config
from libero_simulator import drawer_placement, simulator_runner

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "drawer_plate_far_r1"), str(ROOT / "drawer_grasp_diagnostic_r1")]
from run_plate_far import setup
from run_grasp_trace import main as run_trace


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_runtime_config(parser.parse_args().config)
    target = cfg.metrics_path("libero").parent
    target.mkdir(exist_ok=True, parents=True)
    with (target / "plate_predicate.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "bowl_on_plate"])

        class PlateScorer(simulator_runner.LiberoSimulator):
            def reset(self, **kwargs):
                obs = super().reset(**kwargs)
                self.plate_step = 0
                self.score()
                return obs

            def step(self, action):
                result = super().step(action)
                self.plate_step += 1
                self.score()
                return result

            def score(self):
                on = self.env.env._eval_predicate(["on", drawer_placement.BOWL, "plate_1"])
                writer.writerow([self.plate_step, int(on)])

        with patch.object(simulator_runner, "LiberoSimulator", PlateScorer), \
             patch.object(drawer_placement, "prepare_preopened_drawer", setup), \
             patch.object(drawer_placement, "INSTRUCTION", "put the bowl on the plate"):
            run_trace()


if __name__ == "__main__":
    main()
