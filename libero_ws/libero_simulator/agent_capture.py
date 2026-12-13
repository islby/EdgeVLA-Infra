"""Ubuntu-only camera frames and synchronized drawer ground truth."""
import csv
from pathlib import Path
from tempfile import mkdtemp

import cv2


class AgentCapture:
    def __init__(self, metrics_directory, interval):
        self.observer = None
        self.interval = interval
        self.directory = Path(mkdtemp(prefix="camera_agent_", dir=metrics_directory))
        with (self.directory / "frames.csv").open("x", newline="") as stream:
            csv.writer(stream).writerow(["episode_id", "step", "phase", "drawer_qpos_m", "image"])

    def record(self, simulator, episode_id, step, terminal=None):
        if terminal is None and step % self.interval:
            return
        phase = terminal or ("start" if step == 0 else "periodic")
        if self.observer is not None and self.observer.buffered and terminal is None:
            self.observer.schedule(episode_id, step, lambda actual: self._capture(simulator, episode_id, actual, phase))
            return
        frame = self._capture(simulator, episode_id, step, phase)
        if self.observer is not None and terminal is None:
            self.observer.submit(episode_id, step, *frame)
        return frame[0]

    def _capture(self, simulator, episode_id, step, phase):
        rgb, qpos = simulator.get_agent_observation()
        name = f"ep{episode_id:03d}_step{step:06d}.jpg"
        ok, encoded = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
                                     [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise OSError(f"Cannot encode camera_agent frame {name}")
        jpeg = encoded.tobytes()
        (self.directory / name).write_bytes(jpeg)
        with (self.directory / "frames.csv").open("a", newline="") as stream:
            csv.writer(stream).writerow([episode_id, step, phase, qpos, name])
        return name, jpeg, rgb.shape[1], rgb.shape[0]
