"""Run the ordinary LIBERO runner with a read-only, per-step bowl trace."""
import argparse
import csv
from unittest.mock import patch

import numpy as np
from edgevla_runtime import load_runtime_config
from libero_simulator import simulator_runner


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--config", required=True)
    cfg = load_runtime_config(args.parse_args().config)
    directory = cfg.metrics_path("libero").parent
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "top_drawer_trace.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "eef_x_m", "eef_y_m", "eef_z_m", "bowl_x_m", "bowl_y_m",
                         "bowl_z_m", "eef_to_bowl_m", "top_qpos_m", "top_open",
                         "bowl_in_top_drawer", "eef_to_handle_center_m", "left_contact", "right_contact",
                         "lateral_m", "outward_m", "up_m"])

        class TracedSimulator(simulator_runner.LiberoSimulator):
            def record(self):
                sim = self.env.sim
                eef = sim.data.site_xpos[self.env.env.robots[0].eef_site_id]
                bowl = sim.data.get_body_xpos("akita_black_bowl_1_main")
                qpos = sim.data.get_joint_qpos("wooden_cabinet_1_top_level")
                opened = self.env.env._eval_predicate(["open", "wooden_cabinet_1_top_region"])
                robot = self.env.env.robots[0]
                names = [sim.model.geom_id2name(i) for i in self.handle]
                contacts = [self.env.env.check_contact(robot.gripper.important_geoms[finger], names)
                            for finger in ("left_finger", "right_finger")]
                offset = eef - sim.data.geom_xpos[self.handle[0]]
                distance = np.linalg.norm(offset)
                body = sim.model.geom_bodyid[self.handle[0]]
                local = sim.data.body_xmat[body].reshape(3, 3).T @ offset
                writer.writerow([self.step_number, *eef, *bowl, np.linalg.norm(eef - bowl),
                                 qpos, int(opened), int(self.env.check_success()), distance, *map(int, contacts),
                                 local[0], -local[1], local[2]])

            def reset(self, **kwargs):
                obs = super().reset(**kwargs)
                assert self.task_instruction == "open the top drawer and put the bowl inside"
                assert not self.env.check_success()
                self.task_instruction = "open the top drawer of the cabinet"
                sim = self.env.sim
                m = sim.model
                body = m.jnt_bodyid[m.joint_name2id("wooden_cabinet_1_top_level")]
                # In wooden_cabinet.xml the three frontmost collision boxes form the handle.
                boxes = [i for i in range(m.ngeom) if m.geom_bodyid[i] == body and m.geom_contype[i]]
                self.handle = sorted(boxes, key=lambda i: m.geom_pos[i, 1])[:3]
                assert len(self.handle) == 3
                np.testing.assert_allclose(m.geom_pos[self.handle, 1],
                                           [-0.10161, -0.08348, -0.08348], atol=0.0001)
                self.step_number = 0
                self.record()
                return obs

            def step(self, action):
                result = super().step(action)
                self.step_number += 1
                self.record()
                return result

        with patch.object(simulator_runner, "LiberoSimulator", TracedSimulator):
            simulator_runner.main()


if __name__ == "__main__":
    main()
