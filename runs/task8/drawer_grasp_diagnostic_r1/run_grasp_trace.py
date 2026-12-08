import argparse
import csv
from unittest.mock import patch

import numpy as np
from edgevla_runtime import load_runtime_config
from libero_simulator import simulator_runner


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_runtime_config(parser.parse_args().config)
    directory = cfg.metrics_path("libero").parent
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "grasp.csv").open("x", newline="") as f:
        out = csv.writer(f)
        out.writerow(["step", "cmd", "left_joint_m", "right_joint_m", "opening_m", "left_contact",
                      "right_contact", "eef_to_bowl_m", "bowl_x_m", "bowl_y_m", "bowl_z_m",
                      "eef_x_m", "eef_y_m", "eef_z_m"])

        class Trace(simulator_runner.LiberoSimulator):
            def reset(self, **kwargs):
                obs = super().reset(**kwargs)
                self.number = 0
                self.record("")
                return obs

            def step(self, action):
                result = super().step(action)
                self.number += 1
                self.record(float(action[-1]))
                return result

            def record(self, cmd):
                env = self.env.env
                sim = env.sim
                robot = env.robots[0]
                gripper = robot.gripper
                bowl = env.get_object("akita_black_bowl_1")
                eef = sim.data.site_xpos[robot.eef_site_id]
                pos = sim.data.get_body_xpos("akita_black_bowl_1_main")
                joints = [float(sim.data.get_joint_qpos(j)) for j in gripper.joints]
                contacts = [int(env.check_contact(gripper.important_geoms[side], bowl))
                            for side in ("left_finger", "right_finger")]
                out.writerow([self.number, cmd, *joints, abs(joints[0]-joints[1]), *contacts,
                              np.linalg.norm(pos-eef), *pos, *eef])

        with patch.object(simulator_runner, "LiberoSimulator", Trace):
            simulator_runner.main()


if __name__ == "__main__":
    main()
