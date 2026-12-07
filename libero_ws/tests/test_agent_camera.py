import csv

import numpy as np

from libero_simulator.agent_capture import AgentCapture


def test_capture_schedule_and_terminal_priority(tmp_path):
    class Simulator:
        def get_agent_observation(self):
            return np.zeros((768, 768, 3), dtype=np.uint8), -0.15

    capture = AgentCapture(tmp_path, interval=2)
    for step in range(5):
        capture.record(Simulator(), 1, step, terminal="success" if step == 4 else None)
    capture.record(Simulator(), 2, 0)
    with (capture.directory / "frames.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["episode_id"], r["step"], r["phase"]) for r in rows] == [
        ("1", "0", "start"), ("1", "2", "periodic"), ("1", "4", "success"), ("2", "0", "start")]
    for row in rows:
        assert float(row["drawer_qpos_m"]) == -0.15
        assert (capture.directory / row["image"]).is_file()


def test_observer_correlates_late_terminal_and_expires_missing_reply(tmp_path):
    import json
    import zmq
    from libero_simulator.drawer_observer import DrawerObserver
    from libero_simulator.proto.observation_pb2 import ImageFrame

    with zmq.Context() as context:
        with context.socket(zmq.ROUTER) as server:
            server.bind("inproc://drawer")
            observer = DrawerObserver(context, "inproc://drawer", tmp_path, 0.05)
            try:
                observer.submit(1, 192, "a.jpg", b"jpeg", 768, 768)
                route, empty, tag, request, frame = server.recv_multipart()
                assert (empty, tag, request) == (b"", b"observe.v1", b"1")
                assert ImageFrame.FromString(frame).camera_name == "camera_agent"
                server.send_multipart([route, b"", json.dumps(dict(request_id=1, raw="open",
                                      status="ok", decision_ms=1)).encode()])
                assert observer.socket.poll(1000)
                observer.poll(2, 0)
                observer.submit(2, 0, "b.jpg", b"jpeg", 768, 768)
            finally:
                observer.close(2, 0)
    with (tmp_path / "qwen_observations.csv").open() as stream:
        first, second = list(csv.DictReader(stream))
    assert (first['episode_id'], first['capture_step'], first['reply_episode_id']) == ('1', '192', '2')
    assert first['raw'] == 'open' and float(first['rtt_ms']) >= 0
    assert second['status'] == 'timeout'
