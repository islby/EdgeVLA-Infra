"""Replay a successful bowl placement, then execute the middle drawer instruction."""
import argparse
import csv
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from edgevla_runtime import load_runtime_config
from libero_simulator import simulator_runner

OPEN = ["open", "wooden_cabinet_1_middle_region"]
BOWL = "akita_black_bowl_1_main"
FULL = "open the top drawer and put the bowl inside"
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_runtime_config(parser.parse_args().config)
    mode = os.environ["HANDOFF_MODE"]
    assert mode in ("place", "middle")
    snapshot = Path(__file__).with_name(f"placement_{cfg.data['experiment']['name'][-1]}.npz")
    directory = cfg.metrics_path("libero").parent
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "state.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["branch_step", "top_qpos_m", "middle_open", "bowl_x", "bowl_y", "bowl_z",
                         "eef_to_bowl_m", "success", "eef_x", "eef_y", "eef_z", "middle_qpos_m"])

        class Trial(simulator_runner.LiberoSimulator):
            def measure(self):
                sim = self.env.sim
                bowl = sim.data.get_body_xpos(BOWL)
                eef = sim.data.site_xpos[self.env.env.robots[0].eef_site_id]
                writer.writerow([self.steps, sim.data.get_joint_qpos("wooden_cabinet_1_top_level"),
                                 int(self.env.env._eval_predicate(OPEN)), *bowl,
                                 np.linalg.norm(eef - bowl), int(self.env.check_success()), *eef,
                                 sim.data.get_joint_qpos("wooden_cabinet_1_middle_level")])

            def reset(self, **kwargs):
                obs = super().reset(**kwargs)
                assert self.task_instruction == FULL
                self.prefix = []
                if mode == "middle":
                    with np.load(snapshot) as archive:
                        for action in archive["actions"]:
                            super().step(action)
                            obs = self.get_observation()
                        np.testing.assert_array_equal(self.env.sim.get_state().flatten(), archive["physics"])
                        for name, value in obs.items():
                            np.testing.assert_array_equal(value, archive[name])
                    assert self.env.check_success() and not self.env.env._eval_predicate(OPEN)
                    self.task_instruction = "open the middle drawer of the cabinet"
                    print("Placement terminal state and policy observations matched exactly", flush=True)
                self.steps = 0
                self.measure()
                return obs

            def step(self, action):
                result = super().step(action)
                self.steps += 1
                self.measure()
                if mode == "place":
                    self.prefix.append(action.copy())
                    if self.env.check_success():
                        with snapshot.open("xb") as out:
                            np.savez_compressed(out, actions=self.prefix, physics=self.env.sim.get_state().flatten(),
                                                **self.get_observation())
                    return result
                both = bool(self.env.check_success() and self.env.env._eval_predicate(OPEN))
                return result[0], float(both), both, result[3]

        with patch.object(simulator_runner, "LiberoSimulator", Trial):
            simulator_runner.main()


if __name__ == "__main__":
    main()
