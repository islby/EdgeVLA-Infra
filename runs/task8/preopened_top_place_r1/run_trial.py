"""Evaluate the placement instruction in task 3 from a pre-opened top drawer."""
import argparse
import csv
import os
from unittest.mock import patch

import numpy as np
from edgevla_runtime import load_runtime_config
from libero_simulator import simulator_runner

BOWL = "akita_black_bowl_1_main"
JOINT = "wooden_cabinet_1_top_level"
OPEN = ["open", "wooden_cabinet_1_top_region"]
INSTRUCTION = "put the bowl in the top drawer of the cabinet"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    # simulator_runner parses the same argv; select the paired control via the environment.
    cfg = load_runtime_config(parser.parse_args().config)
    directory = cfg.metrics_path("libero").parent
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "placement.csv").open("x", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["step", "top_qpos_m", "top_open", "bowl_x", "bowl_y", "bowl_z",
                         "eef_to_bowl_m", "success"])

        class PlacementTrial(simulator_runner.LiberoSimulator):
            def record(self):
                d = self.env.sim.data
                bowl = d.get_body_xpos(BOWL)
                eef = d.site_xpos[self.env.env.robots[0].eef_site_id]
                writer.writerow([self.steps, d.get_joint_qpos(JOINT),
                                 int(self.env.env._eval_predicate(OPEN)), *bowl,
                                 np.linalg.norm(eef - bowl), int(self.env.check_success())])

            def reset(self, **kwargs):
                super().reset(**kwargs)
                assert self.task_instruction == "open the top drawer and put the bowl inside"
                sim = self.env.sim
                initial_bowl = sim.data.get_body_xpos(BOWL).copy()
                assert not self.env.env._eval_predicate(OPEN) and not self.env.check_success()
                addr = sim.model.get_joint_qpos_addr(JOINT)
                # Match the open plateau measured during the successful full-instruction trial.
                sim.data.qpos[addr] = -0.15962
                sim.forward()
                self.env.env._get_observations(force_update=True)
                np.testing.assert_allclose(sim.data.get_body_xpos(BOWL), initial_bowl, atol=1e-8)
                assert self.env.env._eval_predicate(OPEN) and not self.env.check_success()
                if os.environ.get("PLACEMENT_FULL_GOAL") != "1":
                    self.task_instruction = INSTRUCTION
                self.steps = 0
                self.record()
                return self.get_observation()

            def step(self, action):
                result = super().step(action)
                self.steps += 1
                self.record()
                return result

        with patch.object(simulator_runner, "LiberoSimulator", PlacementTrial):
            simulator_runner.main()


if __name__ == "__main__":
    main()
