"""Control the initial middle drawer opening with the arm at the official reset pose."""
import argparse
import csv
import os
from pathlib import Path
from unittest.mock import patch

import hashlib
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
    assert mode in ("closed", "open")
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
                super().reset(**kwargs)
                assert self.task_instruction == FULL
                sim = self.env.sim
                addr = sim.model.get_joint_qpos_addr("wooden_cabinet_1_middle_level")
                if mode == "open":
                    sim.data.qpos[addr] = -0.1438384584183328
                sim.forward()
                comparable = np.concatenate([np.delete(sim.data.qpos, addr), sim.data.qvel])
                print("Matched-state digest:", hashlib.sha256(comparable.tobytes()).hexdigest(), flush=True)
                assert bool(self.env.env._eval_predicate(OPEN)) == (mode == "open")
                self.env.env._get_observations(force_update=True)
                obs = self.get_observation()
                self.steps = 0
                self.measure()
                return obs

            def step(self, action):
                result = super().step(action)
                self.steps += 1
                self.measure()
                return result

        with patch.object(simulator_runner, "LiberoSimulator", Trial):
            simulator_runner.main()


if __name__ == "__main__":
    main()
