"""Compare orientation conventions on identical JPEGs, text, weights and flow noise."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from huggingface_hub import snapshot_download
from edgevla_client.policies.smolvla_policy import SmolVLAPolicyWrapper
from edgevla_client.transport.protocol_codec import DecodedObservation, ProtocolCodec

parser = argparse.ArgumentParser()
parser.add_argument("images", type=Path)
args = parser.parse_args()
rev = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
model = SmolVLAPolicyWrapper(snapshot_download("lerobot/smolvla_libero", revision=rev, local_files_only=True),
                             "cuda", 10, 200)
model.load()
images = {name: cv2.cvtColor(cv2.imread(str(args.images / f"00001_{name}.jpg")), cv2.COLOR_BGR2RGB)
          for name in ("camera_main", "camera_wrist")}
row = json.loads(Path("ubuntu_reset.json").read_text())[0]
goal = "open the top drawer and put the bowl inside"
def predict(axis):
    state = np.array(row["state"], dtype=np.float32)
    state[3:6] = axis
    packet = DecodedObservation(observation_id=1, timestamp_ns=0, task_instruction=goal,
                                images=images, robot_state=state)
    inputs = ProtocolCodec.prepare_for_model(packet, device="cuda")
    inputs["task"] = goal
    model.reset()
    torch.manual_seed(0)
    return model.predict_action_chunk(inputs).copy()

old = predict(row["state"][3:6])
control = predict(row["state"][3:6])
new = predict(row["official_axis"])
np.testing.assert_array_equal(old, control)
report = dict(revision=rev, policy_seed=0, shape=list(old.shape), repeat_max_abs=float(abs(control-old).max()),
              mean_abs_by_dim=abs(old-new).mean(axis=0).tolist(), max_abs=float(abs(old-new).max()),
              current_first=old[0].tolist(), official_first=new[0].tolist())
Path("same_frame.json").write_text(json.dumps(report, indent=2))
