"""Measure the first observation before and after LeRobot's ten settling actions."""
import json
import numpy as np
from libero_simulator.environment import LiberoSimulator

sim = LiberoSimulator(smolvla_observation=True, agent_camera=True)
try:
    sim.reset(task_id=3, init_state_id=1, seed=0)
    m = sim.env.sim.model
    d = sim.env.sim.data
    robot = sim.env.env.robots[0]
    body = m.jnt_bodyid[m.joint_name2id("wooden_cabinet_1_top_level")]
    handle = min((i for i in range(m.ngeom) if m.geom_bodyid[i] == body and m.geom_contype[i]),
                 key=lambda i: m.geom_pos[i, 1])
    rows = []
    for step in range(11):
        if step in (0, 10):
            obs = sim.get_observation()
            quat = sim.env.env._get_observations()["robot0_eef_quat"].astype(np.float32)
            w = np.clip(quat[3], -1, 1)
            official = quat[:3] * (2 * np.arccos(w) / np.sqrt(1-w*w))
            rows.append(dict(settling_steps=step, state=obs["state"].tolist(), quat=quat.tolist(), official_axis=official.tolist(),
                             bowl_z=float(d.get_body_xpos("akita_black_bowl_1_main")[2]),
                             handle_distance=float(np.linalg.norm(d.site_xpos[robot.eef_site_id] - d.geom_xpos[handle]))))
        if step < 10:
            sim.step([0, 0, 0, 0, 0, 0, -1])
    print(json.dumps(rows, indent=2))
finally:
    sim.env.close()
