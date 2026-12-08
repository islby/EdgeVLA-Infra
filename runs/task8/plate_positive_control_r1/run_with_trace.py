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
    with (directory / "grasp_trace.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["step", "eef_x_m", "eef_y_m", "eef_z_m", "bowl_x_m", "bowl_y_m",
                         "bowl_z_m", "eef_to_bowl_m", "plate_x_m", "plate_y_m", "plate_z_m",
                         "bowl_on_plate"])

        class TracedSimulator(simulator_runner.LiberoSimulator):
            def record(self):
                sim = self.env.sim
                eef = sim.data.site_xpos[self.env.env.robots[0].eef_site_id]
                bowl = sim.data.get_body_xpos("akita_black_bowl_1_main")
                plate = sim.data.get_body_xpos("plate_1_main")
                writer.writerow([self.step_number, *eef, *bowl, np.linalg.norm(eef - bowl),
                                 *plate, int(self.env.check_success())])

            def reset(self, **kwargs):
                obs = super().reset(**kwargs)
                assert self.task_instruction == "put the bowl on the plate"
                assert not self.env.check_success()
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
