"""Recreate aligned policy and observer payloads from one recorded action prefix."""
import argparse
import hashlib
from pathlib import Path
import cv2
import numpy as np
from libero_simulator.environment import LiberoSimulator
from libero_simulator.observation import ObservationSerializer
from libero_simulator.proto.observation_pb2 import ImageFrame

parser = argparse.ArgumentParser()
parser.add_argument("prefix", type=Path)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(exist_ok=True)
sim = LiberoSimulator(smolvla_observation=True, agent_camera=True)
obs = sim.reset(task_id=3, init_state_id=1, seed=0)
sim.observed_drawer = "top"
with np.load(args.prefix) as data:
    assert len(data["actions"]) >= 160
    for step, action in enumerate(data["actions"][:160]):
        if step % 4 == 0:
            payload = ObservationSerializer.serialize(obs, step//4+1, 0, task_instruction=sim.task_instruction, jpeg_quality=80)
            (args.output/f"p{step}").write_bytes(payload)
        if step % 10 == 0:
            rgb, _ = sim.get_agent_observation()
            ok, jpg = cv2.imencode(".jpg", rgb[:,:,::-1], [cv2.IMWRITE_JPEG_QUALITY,80])
            assert ok
            frame = ImageFrame(camera_name="camera_agent", width=rgb.shape[1], height=rgb.shape[0],
                               encoding="jpeg", data=jpg.tobytes())
            (args.output/f"v{step}").write_bytes(frame.SerializeToString())
        sim.step(action)
        obs = sim.get_observation()
sim.env.close()
