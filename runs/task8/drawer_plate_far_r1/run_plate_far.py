"""Only change the plate's XY position after the standard pre-opened reset."""
import json
from pathlib import Path
import sys
from unittest.mock import patch

import cv2
import numpy as np
from libero_simulator import drawer_placement
from libero_simulator.environment import LiberoSimulator

HERE = Path(__file__).resolve().parent
original_setup = drawer_placement.prepare_preopened_drawer


def setup(wrapper):
    original_setup(wrapper)
    sim = wrapper.sim
    m, d = sim.model, sim.data
    plate = m.body_name2id("plate_1_main")
    adr = m.jnt_qposadr[m.body_jntadr[plate]]
    before = d.body_xpos[plate, :2].copy()
    drawer = d.get_site_xpos(drawer_placement.REGION)[:2].copy()
    start = d.qpos.copy()
    delta = 0.05 * (before - drawer) / np.linalg.norm(before - drawer)
    d.qpos[adr:adr + 2] += delta
    sim.forward()
    after = d.body_xpos[plate, :2].copy()
    np.testing.assert_allclose(after - before, delta)
    idx = [adr, adr + 1]
    np.testing.assert_array_equal(np.delete(start, idx), np.delete(d.qpos, idx))
    table = m.geom_name2id("table_collision")
    # Each plate geom's bounding sphere must fit inside the tabletop footprint.
    np.testing.assert_allclose(d.geom_xmat[table].reshape(3, 3), np.eye(3), atol=1e-8)
    geoms = np.where(m.geom_bodyid == plate)[0]
    margins = m.geom_size[table, :2] - abs(d.geom_xpos[geoms, :2] - d.geom_xpos[table, :2]) - m.geom_rbound[geoms, None]
    assert margins.min() > 0
    contacts = [c for c in d.contact[:d.ncon] if (c.geom1 in geoms or c.geom2 in geoms)
                and table not in (c.geom1, c.geom2)]
    assert not contacts
    wrapper.env._get_observations(force_update=True)
    report = dict(before_xy_m=before.tolist(), after_xy_m=after.tolist(),
                  drawer_xy_m=drawer.tolist(), delta_xy_m=delta.tolist(),
                  center_distance_before_m=float(np.linalg.norm(before-drawer)),
                  center_distance_after_m=float(np.linalg.norm(after-drawer)),
                  conservative_table_margin_m=float(margins.min()), non_table_contacts=len(contacts))
    print("plate layout:", json.dumps(report), flush=True)
    return report


if __name__ == "__main__":
    with patch.object(drawer_placement, "prepare_preopened_drawer", setup):
        if sys.argv[1:] == ["--preview"]:
            env = LiberoSimulator(smolvla_observation=True)
            try:
                obs = env.reset(task_id=0, init_state_id=0, seed=0, preopened_bowl_test=True)
                for key in ("image_main", "image_wrist"):
                    assert cv2.imwrite(str(HERE / f"reset_{key}.jpg"), cv2.cvtColor(obs[key], cv2.COLOR_RGB2BGR))
            finally:
                env.env.close()
        else:
            sys.path.insert(0, str(HERE.parent / "drawer_grasp_diagnostic_r1"))
            from run_grasp_trace import main
            main()
