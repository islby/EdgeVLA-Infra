"""Replay a successful bowl placement, then execute the middle drawer instruction."""
import argparse
import csv
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from edgevla_runtime import load_runtime_config
from libero_simulator import simulator_runner

FULL = "open the top drawer and put the bowl inside"
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_runtime_config(parser.parse_args().config)
    mode = os.environ["HANDOFF_MODE"]
    assert mode in ("handoff", "control", "reverse", "retreat")
    seed = cfg.data["experiment"]["name"][-1]
    snapshot = Path(__file__).resolve().parents[1] / "reverse_drawers_r1" / f"placement_{seed}.npz"
    if mode == "reverse":
        snapshot = Path(__file__).parent / "control0/stove_terminal.npz"
    directory = cfg.metrics_path("libero").parent
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "state.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "bowl_in_top", "stove_on"])

        class Trial(simulator_runner.LiberoSimulator):
            def measure(self):
                bowl = bool(self.env.check_success())
                stove = bool(self.env.env._eval_predicate(["turnon", "flat_stove_1"]))
                writer.writerow([self.steps, int(bowl), int(stove)])
                return bowl, stove

            def reset(self, **kwargs):
                obs = super().reset(**kwargs)
                assert self.task_instruction == FULL
                sim = self.env.sim
                site = self.env.env.robots[0].eef_site_id
                home = sim.data.site_xpos[site].copy()
                home_rot = Rotation.from_matrix(sim.data.site_xmat[site].reshape(3, 3).copy())
                if mode in ("handoff", "reverse", "retreat"):
                    with np.load(snapshot) as archive:
                        for action in archive["actions"]:
                            super().step(action)
                            obs = self.get_observation()
                        np.testing.assert_array_equal(self.env.sim.get_state().flatten(), archive["physics"])
                        for name, value in obs.items():
                            np.testing.assert_array_equal(value, archive[name])
                    assert bool(self.env.check_success()) == (mode != "reverse")
                    print("First-skill terminal state and policy observations matched exactly", flush=True)
                if mode == "retreat":
                    # Open at the bowl, lift clear of the rim, then restore the measured reset pose.
                    lift = sim.data.site_xpos[site].copy()
                    lift[2] += 0.12
                    for tick in range(70):
                        action = np.zeros(7)
                        action[-1] = -1
                        if tick >= 6:
                            target = lift if tick < 25 else home
                            action[:3] = np.clip((target-sim.data.site_xpos[site])/0.05, -0.35, 0.35)
                        if tick >= 25:
                            orientation = Rotation.from_matrix(sim.data.site_xmat[site].reshape(3, 3).copy())
                            action[3:6] = np.clip((home_rot*orientation.inv()).as_rotvec()/0.5, -0.3, 0.3)
                        super().step(action)
                    assert self.env.check_success(), "bowl displaced during retreat"
                    print("Retreat position error (m):", np.linalg.norm(home-sim.data.site_xpos[site]), flush=True)
                    obs = self.get_observation()
                self.task_instruction = FULL if mode == "reverse" else "turn on the stove"
                self.steps = 0
                self.actions = []
                _, stove = self.measure()
                assert stove == (mode == "reverse")
                return obs

            def step(self, action):
                result = super().step(action)
                self.steps += 1
                bowl, stove = self.measure()
                if mode == "control":
                    self.actions.append(action.copy())
                    if stove:
                        np.savez_compressed(directory / "stove_terminal.npz", actions=self.actions, physics=self.env.sim.get_state().flatten(), **self.get_observation())
                both = stove and (bowl or mode == "control")
                return result[0], float(both), both, result[3]

        with patch.object(simulator_runner, "LiberoSimulator", Trial):
            simulator_runner.main()


if __name__ == "__main__":
    main()
