"""Capture a physical handoff and reconstruct controller history by exact action replay."""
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
MIDDLE = "open the middle drawer of the cabinet"


INSTRUCTIONS = {"direct": FULL, "retreat": FULL}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_runtime_config(parser.parse_args().config)
    mode = os.environ["HANDOFF_MODE"]
    assert mode == "capture" or mode in INSTRUCTIONS
    path = Path(__file__).with_name("handoff.npz")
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

            def snapshot(self, obs):
                return dict(physics=self.env.sim.get_state().flatten().copy(),
                            **{key: value.copy() for key, value in obs.items()})

            def reset(self, **kwargs):
                obs = super().reset(**kwargs)
                assert self.task_instruction == FULL
                self.steps = 0
                self.prefix = []
                robot = self.env.env.robots[0]
                home = self.env.sim.data.site_xpos[robot.eef_site_id].copy()
                if mode == "capture":
                    self.task_instruction = MIDDLE
                if mode != "capture":
                    with np.load(path, allow_pickle=False) as data:
                        for action in data["prefix"]:
                            super().step(action)
                            obs = self.get_observation()
                        for key, value in self.snapshot(obs).items():
                            np.testing.assert_array_equal(value, data[key], err_msg=key)
                    assert self.env.env._eval_predicate(OPEN) and not self.env.check_success()
                    if mode == "retreat":
                        # Release at the handle, then move toward the reset EEF position.
                        for tick in range(30):
                            action = np.zeros(7)
                            action[-1] = -1
                            if tick >= 5:
                                eef = self.env.sim.data.site_xpos[robot.eef_site_id]
                                action[:3] = np.clip((home - eef) / 0.05, -0.35, 0.35)
                            super().step(action)
                        assert self.env.env._eval_predicate(OPEN), "middle drawer closed during retreat"
                        obs = self.get_observation()
                    self.task_instruction = INSTRUCTIONS[mode]
                    print("Handoff physics, state, joints and both camera arrays matched exactly", flush=True)
                self.measure()
                return obs

            def step(self, action):
                result = super().step(action)
                self.steps += 1
                self.measure()
                if mode == "capture":
                    self.prefix.append(action.copy())
                    if self.env.env._eval_predicate(OPEN):
                        assert not self.env.check_success()
                        with path.open("xb") as out:
                            np.savez_compressed(out, prefix=self.prefix, **self.snapshot(self.get_observation()))
                        print(f"Capture complete at step {self.steps}", flush=True)
                        # End only the capture run. Scoring uses the two continuations.
                        return result[0], result[1], True, result[3]
                return result

        with patch.object(simulator_runner, "LiberoSimulator", Trial):
            simulator_runner.main()


if __name__ == "__main__":
    main()
