"""Log the first adjacent open pair at reply time; policy execution stays independent."""
import argparse
import csv
from unittest.mock import patch
from edgevla_runtime import load_runtime_config
from libero_simulator import simulator_runner as runner

JOINT = "wooden_cabinet_1_top_level"
OPEN = ["open", "wooden_cabinet_1_top_region"]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    cfg = load_runtime_config(parser.parse_args().config)
    cadence = cfg.data["libero"]["agent_capture_every"]
    dest = cfg.metrics_path("libero").parent
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "phase.csv").open("x", newline="") as phase_file, (dest / "truth.csv").open("x", newline="") as truth_file:
        phase = csv.writer(phase_file)
        phase.writerow(["episode", "capture_first", "capture_second", "reply_step"])
        truth = csv.writer(truth_file)
        truth.writerow(["step", "top_qpos_m", "top_open", "task_success"])

        class Observer(runner.DrawerObserver):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                original_writer = self.writer
                seen = set()
                emitted = set()

                class Records:
                    def writerow(self, row):
                        original_writer.writerow(row)
                        _, ep, step, _, status, raw, _, _, reply_ep, receipt = row
                        if status != "ok" or ep != reply_ep or raw.strip().lower().rstrip(".") != "open":
                            return
                        seen.add((ep, step))
                        if ep not in emitted:
                            for first in (step-cadence, step):
                                if (ep, first) in seen and (ep, first+cadence) in seen:
                                    phase.writerow([ep, first, first+cadence, receipt])
                                    phase_file.flush()
                                    emitted.add(ep)
                                    break
                self.writer = Records()

        class Simulator(runner.LiberoSimulator):
            def record(self):
                truth.writerow([self.step_id, self.env.sim.data.get_joint_qpos(JOINT),
                                int(self.env.env._eval_predicate(OPEN)), int(self.env.check_success())])

            def reset(self, **kwargs):
                obs = super().reset(**kwargs)
                self.step_id = 0
                self.record()
                return obs

            def step(self, action):
                result = super().step(action)
                self.step_id += 1
                self.record()
                return result

            def get_agent_observation(self):
                frame, _ = super().get_agent_observation()
                return frame, float(self.env.sim.data.get_joint_qpos(JOINT))

        with patch.object(runner, "LiberoSimulator", Simulator), patch.object(runner, "DrawerObserver", Observer):
            runner.main()

if __name__ == "__main__":
    main()
