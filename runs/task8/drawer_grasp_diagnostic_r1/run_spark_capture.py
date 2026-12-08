from edgevla_client.config.runtime_config import read_spark_config
from edgevla_client.main import run_server
from edgevla_client.transport.observation_pb2 import RobotObservation


def main():
    cfg = read_spark_config()
    images = cfg.metrics_path("spark").parent / "policy_images"
    images.mkdir()

    def record(payload):
        obs = RobotObservation.FromString(payload)
        for frame in obs.images:
            if frame.camera_name in ("camera_main", "camera_wrist"):
                (images / f"{obs.header.message_id:05d}_{frame.camera_name}.jpg").write_bytes(frame.data)

    run_server(cfg, on_observation=record)


if __name__ == "__main__":
    main()
