import csv

import numpy as np

from libero_simulator.agent_capture import AgentCapture


def test_capture_schedule_and_terminal_priority(tmp_path):
    class Simulator:
        def get_agent_observation(self):
            return np.zeros((768, 768, 3), dtype=np.uint8), -0.15

    capture = AgentCapture(tmp_path, interval=2)
    for step in range(5):
        capture.record(Simulator(), 1, step, terminal="success" if step == 4 else None)
    capture.record(Simulator(), 2, 0)
    with (capture.directory / "frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["episode_id"], r["step"], r["phase"]) for r in rows] == [
        ("1", "0", "start"), ("1", "2", "periodic"), ("1", "4", "success"), ("2", "0", "start")]
    for row in rows:
        assert float(row["drawer_qpos_m"]) == -0.15
        assert (capture.directory / row["image"]).is_file()
