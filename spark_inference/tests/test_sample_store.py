from pathlib import Path

import numpy as np
import pytest
import torch

from edgevla_client.benchmarking.sample_store import ObservationSampleStore, verify_camera_order
from edgevla_client.transport import observation_pb2
from edgevla_client.transport.protocol_codec import ProtocolCodec

RAW = (Path(__file__).parent / "data/libero_goal_task0_reset.pb").read_bytes()


def test_real_reset_frame_round_trip(tmp_path):
    path = tmp_path / "sample.npz"
    ObservationSampleStore.save(path, RAW)
    raw, obs = ObservationSampleStore.load(path)
    assert raw == RAW
    assert obs.task_instruction == "open the middle drawer of the cabinet"
    assert obs.observation_id == 1
    assert obs.robot_state.shape == (8,)
    for name in ("camera_main", "camera_wrist"):
        assert obs.images[name].shape == (256, 256, 3)
    assert not np.array_equal(obs.images["camera_main"], obs.images["camera_wrist"])


def test_wire_order_does_not_swap_model_features():
    verify_camera_order(RAW)
    obs = ProtocolCodec.decode_observation(RAW)
    inputs = ProtocolCodec.prepare_for_model(obs, device="cpu")
    for name, key in [("camera_main", "image"), ("camera_wrist", "image2")]:
        expected = torch.from_numpy(obs.images[name]).permute(2, 0, 1).float() / 255
        torch.testing.assert_close(inputs[f"observation.images.{key}"][0], expected)


def test_corrupted_sample_fails_load(tmp_path):
    path = tmp_path / "sample.npz"
    ObservationSampleStore.save(path, RAW)
    with np.load(path, allow_pickle=False) as f:
        fields = dict(f)
    fields["camera_main_rgb"][0, 0, 0] ^= 1
    np.savez(path, **fields)
    with pytest.raises(ValueError, match="camera_main_rgb"):
        ObservationSampleStore.load(path)


@pytest.mark.parametrize("name", ["camera_main", "unknown", ""])
def test_invalid_camera_names(name):
    msg = observation_pb2.RobotObservation.FromString(RAW)
    msg.images[1].camera_name = name
    assert ProtocolCodec.decode_observation(msg.SerializeToString()) is None
