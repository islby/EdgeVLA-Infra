"""Reuse compare_reset.py with the project's shortest-arc rotation encoding."""
import runpy
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation
from lerobot.sim.integrations import libero

def shortest_axis(q):
    q = np.asarray(q)
    return Rotation.from_quat(q.reshape(-1, 4)).as_rotvec().reshape(q.shape[:-1] + (3,)).astype(np.float32)

with patch.object(libero, "_quat_to_axisangle", shortest_axis):
    runpy.run_path(str(Path(__file__).with_name("compare_reset.py")))
