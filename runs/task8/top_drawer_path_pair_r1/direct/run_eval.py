"""Run the installed LeRobot synchronous rollout with Task 3's first alternate initial state."""
import csv
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import mujoco
import numpy as np
import torch
from huggingface_hub import snapshot_download
from lerobot.envs.configs import LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.scripts.lerobot_eval import rollout
from lerobot.sim.integrations.libero import LiberoEnv

REV = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
INITIAL = "acd41999401211210e0f72397b0675d42bf32cd44f1a92fe0ca1a187d034b1e4"
TASK = "open the top drawer and put the bowl inside"


def main():
    suite = LiberoEnvConfig(task="libero_goal", task_ids=[3], observation_width=256,
                            observation_height=256, episode_length=500,
                            camera_name_mapping={"agentview_image": "camera1",
                                                 "robot0_eye_in_hand_image": "camera2"})
    snapshot = snapshot_download("lerobot/smolvla_libero", revision=REV, local_files_only=True)
    policy = SmolVLAPolicy.from_pretrained(snapshot).to("cuda").eval()
    env_pre, env_post = make_env_pre_post_processors(env_cfg=suite, policy_cfg=policy.config)
    pre, post = make_pre_post_processors(policy.config, pretrained_path=snapshot,
                                          preprocessor_overrides={"device_processor": {"device": "cuda"}})
    original_reset, original_step = LiberoEnv.reset, LiberoEnv.step
    rows = []

    def sample(env):
        sim = env._env.sim
        model = sim.model
        robot = env._env.env.robots[0]
        body = model.jnt_bodyid[model.joint_name2id("wooden_cabinet_1_top_level")]
        boxes = [i for i in range(model.ngeom) if model.geom_bodyid[i] == body and model.geom_contype[i]]
        handle = sorted(boxes, key=lambda i: model.geom_pos[i, 1])[:3]
        np.testing.assert_allclose(model.geom_pos[handle, 1], [-.10161, -.08348, -.08348], atol=.0001)
        names = [model.geom_id2name(i) for i in handle]
        eef = sim.data.site_xpos[robot.eef_site_id]
        contacts = [int(env._env.env.check_contact(robot.gripper.important_geoms[f], names))
                    for f in ("left_finger", "right_finger")]
        rows.append({"step": len(rows), "top_qpos_m": float(sim.data.get_joint_qpos("wooden_cabinet_1_top_level")),
                     "top_open": int(env._env.env._eval_predicate(["open", "wooden_cabinet_1_top_region"])),
                     "bowl_in_top_drawer": int(env._env.check_success()),
                     "eef_to_handle_center_m": float(np.linalg.norm(eef - sim.data.geom_xpos[handle[0]])),
                     "left_contact": contacts[0], "right_contact": contacts[1]})

    def reset(env, *args, **kwargs):
        assert hashlib.sha256(env._init_states[1].tobytes()).hexdigest() == INITIAL
        assert env.task_description == TASK
        env.init_state_id = 1
        result = original_reset(env, *args, **kwargs)
        rows.clear()
        sample(env)
        return result

    def step(env, action):
        result = original_step(env, action)
        sample(env)
        return result

    with patch.object(LiberoEnv, "reset", reset), patch.object(LiberoEnv, "step", step):
        env = make_env(suite, n_envs=1, use_async_envs=False)["libero_goal"][3]
        try:
            result = rollout(env, policy, env_pre, env_post, pre, post, seeds=[0], max_episode_steps=500)
        finally:
            env.close()
    with Path("top_drawer_trace.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    summary = dict(task=TASK, seed=0, init_state_id=1, init_sha256=INITIAL, revision=REV,
                   mujoco=mujoco.__version__, action_steps=policy.config.n_action_steps,
                   steps=len(rows)-1, success=bool(result["success"].any()),
                   max_reward=float(result["reward"].max()))
    print(summary, flush=True)
    Path("summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
