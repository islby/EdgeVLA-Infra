"""Record the official simulator's true post-reset state and world geometry."""
import hashlib
import json
import numpy as np
from pathlib import Path
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env
from lerobot.sim.integrations.libero import LiberoEnv
from unittest.mock import patch

suite = LiberoEnvConfig(task="libero_goal", task_ids=[3], observation_width=256, observation_height=256,
                        camera_name_mapping={"agentview_image": "camera1", "robot0_eye_in_hand_image": "camera2"})
old = LiberoEnv.reset
for wait in (0,10):
    def reset(env,*args,**kwargs):
        env.init_state_id = 1
        env.num_steps_wait = wait
        packet = old(env,*args,**kwargs)
        sim = env._env.sim
        d, m = sim.data, sim.model
        body = m.jnt_bodyid[m.joint_name2id("wooden_cabinet_1_top_level")]
        handle = min((i for i in range(m.ngeom) if m.geom_bodyid[i]==body and m.geom_contype[i]),
                     key=lambda i:m.geom_pos[i,1])
        robot = env._env.env.robots[0]
        raw = env._env.env._get_observations()
        row = {"wait": wait, "init_enabled":bool(env.init_states), "init_hash":hashlib.sha256(env._init_states[1].tobytes()).hexdigest(),
               "handle": d.geom_xpos[handle].tolist(), "eef":d.site_xpos[robot.eef_site_id].tolist(),
               "bowl":d.get_body_xpos("akita_black_bowl_1_main").tolist(),"quat":raw["robot0_eef_quat"].tolist(),
               "grip":raw["robot0_gripper_qpos"].tolist()}
        Path(f"official_reset{wait}.json").write_text(json.dumps(row,indent=2))
        return packet
    with patch.object(LiberoEnv,"reset",reset):
        env=make_env(suite,n_envs=1,use_async_envs=False)["libero_goal"][3]
        try:
            env.reset(seed=0)
        finally:
            env.close()
