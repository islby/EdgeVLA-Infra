"""Ubuntu-only camera frames and synchronized drawer ground truth."""
import csv
from pathlib import Path
from tempfile import mkdtemp

import cv2


class AgentCapture:
    def __init__(self, metrics_directory, interval):
        self.interval = interval
        self.directory = Path(mkdtemp(prefix="camera_agent_", dir=metrics_directory))
        with (self.directory / "frames.csv").open("x", newline="") as stream:
            csv.writer(stream).writerow(["episode_id", "step", "phase", "drawer_qpos_m", "image"])

    def record(self, simulator, episode_id, step, terminal=None):
        if terminal is None and step % self.interval:
            return
        phase = terminal or ("start" if step == 0 else "periodic")
        rgb, qpos = simulator.get_agent_observation()
        name = f"ep{episode_id:03d}_step{step:06d}.jpg"
        if not cv2.imwrite(str(self.directory / name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                           [cv2.IMWRITE_JPEG_QUALITY, 80]):
            raise OSError(f"Cannot save camera_agent frame {name}")
        with (self.directory / "frames.csv").open("a", newline="") as stream:
            csv.writer(stream).writerow([episode_id, step, phase, qpos, name])
