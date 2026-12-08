"""Use the normal runner; in official mode change only the three orientation inputs."""
import os
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from libero_simulator.environment import LiberoSimulator

original = LiberoSimulator.get_observation
def observation(sim):
    packet = original(sim)
    if os.environ["AXIS_MODE"] not in ("current", "current_settled") and packet is not None:
        quat = np.asarray(sim.env.env._get_observations()["robot0_eef_quat"], dtype=np.float32)
        w = np.clip(quat[3], -1, 1)
        den = np.sqrt(max(1-w*w, 0))
        packet["state"][3:6] = quat[:3] * (2*np.arccos(w)/den if den > 1e-10 else 0)
    return packet

original_reset = LiberoSimulator.reset
def reset(sim, **kwargs):
    packet = original_reset(sim, **kwargs)
    if os.environ["AXIS_MODE"] in ("settled", "settled_sync", "current_settled"):
        for _ in range(10):
            LiberoSimulator.step(sim, [0, 0, 0, 0, 0, 0, -1])
        packet = sim.get_observation()
    return packet

with patch.object(LiberoSimulator, "get_observation", observation), patch.object(LiberoSimulator, "reset", reset):
    runpy.run_path(str(Path(__file__).resolve().parents[1] / "top_drawer_path_pair_r1/project/run_with_trace.py"),
                   run_name="__main__")
