"""Lossless capture of wire observations and their decoded ACT inputs."""
from pathlib import Path

import numpy as np
import torch

from edgevla_client.transport import observation_pb2
from edgevla_client.transport.protocol_codec import ProtocolCodec


def decode(raw):
    obs = ProtocolCodec.decode_observation(raw)
    if obs is None or obs.robot_state.shape != (8,) or not np.isfinite(obs.robot_state).all():
        raise ValueError("Invalid dual-camera observation or 8-D state")
    return obs


def fields(raw, obs):
    return {
        "sample_format_version": np.int32(1),
        "raw_observation": np.frombuffer(raw, np.uint8),
        "observation_id": np.uint64(obs.observation_id),
        "task_instruction": np.asarray(obs.task_instruction),
        "robot_state": obs.robot_state,
        "camera_main_rgb": obs.images["camera_main"],
        "camera_wrist_rgb": obs.images["camera_wrist"],
    }


class ObservationSampleStore:
    @staticmethod
    def save(path, raw):
        values = fields(raw, decode(raw))
        with Path(path).open("xb") as stream:
            np.savez_compressed(stream, **values)

    @staticmethod
    def load(path):
        with np.load(path, allow_pickle=False) as archive:
            if archive["sample_format_version"].item() != 1:
                raise ValueError(f"{path}: unsupported sample_format_version")
            raw = archive["raw_observation"].tobytes()
            obs = decode(raw)
            for name, expected in fields(raw, obs).items():
                actual = archive[name]
                if actual.dtype != expected.dtype or not np.array_equal(actual, expected):
                    raise ValueError(f"{path}: {name} differs from decoded raw payload")
        return raw, obs


def verify_camera_order(raw):
    message = observation_pb2.RobotObservation.FromString(raw)
    reordered = observation_pb2.RobotObservation()
    reordered.CopyFrom(message)
    del reordered.images[:]
    reordered.images.extend(reversed(list(message.images)))
    first = ProtocolCodec.prepare_for_model(decode(raw), "cpu")
    second = ProtocolCodec.prepare_for_model(decode(reordered.SerializeToString()), "cpu")
    for name in first:
        if not torch.equal(first[name], second[name]):
            raise ValueError(f"Wire camera order changed ACT input {name}")
