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


def test_skill_phase_requires_two_adjacent_captures(tmp_path, capsys):
    import json
    import zmq
    from libero_simulator.drawer_observer import DrawerObserver

    with zmq.Context() as context, context.socket(zmq.ROUTER) as server:
        server.bind("inproc://skill-observer")
        observer = DrawerObserver(context, "inproc://skill-observer", tmp_path, 1)
        skill = "open_top_drawer_and_put_bowl_inside"
        observer.start_skill(skill, 10)
        try:
            for step, raw in [(0, "open"), (10, "closed"), (20, "open"), (30, "open"), (40, "open")]:
                observer.submit(1, step, f"{step}.jpg", b"jpeg", 768, 768)
                route, _, tag, seq, selected, _ = server.recv_multipart()
                assert (tag, selected.decode()) == (b"observe.v2", skill)
                result = dict(request_id=int(seq), status="ok", raw=raw, decision_ms=10)
                server.send_multipart([route, b"", json.dumps(result).encode()])
                assert observer.socket.poll(1000)
                observer.poll(1, step + 2)
        finally:
            observer.close(1, 42)
    with (tmp_path / "phases.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["skill_id"], r["capture_first"], r["capture_second"], r["reply_step"]) for r in rows] == [
        (skill, "20", "30", "32")]
    log = capsys.readouterr().out
    assert log.count("[Agent] OBSERVE") == 5
    assert log.count("[Agent] PHASE") == 1
    assert "captures=20,30 reply_step=32" in log


def test_buffer_gate_preserves_capture_and_blocks_during_refill(tmp_path):
    import json
    import zmq
    from libero_simulator.drawer_observer import DrawerObserver

    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as server:
        server.bind("inproc://buffer")
        observer = DrawerObserver(ctx, "inproc://buffer", tmp_path, 1, min_actions=8)
        try:
            observer.submit(1, 10, "frame.jpg", b"frame", 768, 768)
            observer.dispatch(10, 7, False)
            observer.dispatch(11, 8, True)
            assert not server.poll(10)
            observer.dispatch(12, 8, False)
            assert server.poll(1000)
            route, _, _, rid, _ = server.recv_multipart()
            server.send_multipart([route, b"", json.dumps(dict(request_id=int(rid), status="ok", raw="closed")).encode()])
            assert observer.socket.poll(1000)
            observer.poll(1, 15)
        finally:
            observer.close(1, 15)
    row, = csv.DictReader((tmp_path/"qwen_observations.csv").read_text().splitlines())
    assert (row["capture_step"], row["dispatch_step"], row["reply_step"]) == ("10", "12", "15")


def test_buffered_frames_do_not_cross_skill_or_episode(tmp_path):
    import zmq
    from libero_simulator.drawer_observer import DrawerObserver

    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as server:
        server.bind("inproc://buffer-boundary")
        observer = DrawerObserver(ctx, "inproc://buffer-boundary", tmp_path, 1, min_actions=8)
        try:
            for step in (0, 10):
                observer.submit(1, step, f"{step}.jpg", b"jpeg", 768, 768)
            observer.start_skill("open_middle_drawer", 10)
            observer.submit(1, 20, "20.jpg", b"jpeg", 768, 768)
            observer.discard_deferred("episode_ended")
            observer.dispatch(0, 10, False)
            assert not server.poll(10)
        finally:
            observer.close(1, 20)
    rows = list(csv.DictReader((tmp_path/"qwen_observations.csv").read_text().splitlines()))
    assert [row["status"] for row in rows] == ["superseded", "skill_changed", "episode_ended"]


def test_buffer_renders_at_dispatch(tmp_path):
    import zmq
    from libero_simulator.drawer_observer import DrawerObserver

    class Simulator:
        step = 10

        def get_agent_observation(self):
            assert self.step == 12
            return np.full((8, 8, 3), self.step, np.uint8), self.step

    simulator = Simulator()
    capture = AgentCapture(tmp_path, interval=10)
    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as server:
        server.bind("inproc://fresh")
        observer = DrawerObserver(ctx, "inproc://fresh", capture.directory, 0.01, min_actions=8)
        capture.observer = observer
        try:
            capture.record(simulator, 1, 10)
            observer.dispatch(10, 7, False)
            observer.dispatch(11, 8, True)
            simulator.step = 12
            observer.dispatch(12, 8, False)
            assert server.poll(1000)
        finally:
            observer.close(1, 13)
    frame, = csv.DictReader((capture.directory/"frames.csv").read_text().splitlines())
    report, = csv.DictReader((capture.directory/"qwen_observations.csv").read_text().splitlines())
    assert (frame["step"], float(frame["drawer_qpos_m"])) == ("12", 12)
    assert (report["scheduled_step"], report["capture_step"], report["dispatch_step"]) == ("10", "12", "12")


def test_only_refill_gate_at_zero_threshold(tmp_path):
    import zmq
    from libero_simulator.drawer_observer import DrawerObserver

    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as server:
        server.bind("inproc://only-refill")
        observer = DrawerObserver(ctx, "inproc://only-refill", tmp_path, 0.01,
                                  min_actions=0, defer_during_refill=True)
        try:
            observer.submit(1, 2, "x.jpg", b"x", 1, 1)
            observer.dispatch(2, 10, True)
            assert not server.poll(10)
            observer.dispatch(3, 0, False)
            assert server.poll(1000)
        finally:
            observer.close(1, 3)


def test_gate_records_independent_blockers_without_per_tick_disk_io(tmp_path):
    import zmq
    from libero_simulator.drawer_observer import DrawerObserver

    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as server:
        server.bind("inproc://gate-reasons")
        ob = DrawerObserver(ctx, "inproc://gate-reasons", tmp_path, 0.01, min_actions=8)
        try:
            ob.submit(1, 10, "f.jpg", b"test", 1, 1)
            ob.dispatch(10, 6, True)
            ob.dispatch(11, 7, False)
            ob.dispatch(12, 8, False)
            assert server.poll(500)
        finally:
            ob.close(1, 12)
    row, = csv.DictReader((tmp_path/"qwen_admission.csv").read_text().splitlines())
    assert (row['first_remaining'],row['refill_ticks'],row['low_queue_ticks'],row['decision']) == ('6','1','2','sent')


def test_terminal_saved_while_inflight_periodic_finishes(tmp_path):
    import json
    import zmq
    from libero_simulator.drawer_observer import DrawerObserver

    class Simulator:
        def get_agent_observation(self):
            return np.zeros((8, 8, 3), dtype=np.uint8), 0.1

    capture = AgentCapture(tmp_path, 10)
    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as server:
        server.bind("inproc://terminal-priority")
        observer = DrawerObserver(ctx, "inproc://terminal-priority", capture.directory, 1, min_actions=8)
        capture.observer = observer
        try:
            capture.record(Simulator(), 1, 10)
            observer.dispatch(10, 8, False)
            route, _, _, rid, _ = server.recv_multipart()
            capture.record(Simulator(), 1, 20)
            final_image = capture.record(Simulator(), 1, 21, "success")
            observer.discard_deferred("superseded_by_terminal")
            assert (capture.directory / final_image).is_file()
            assert int(rid) in observer.pending
            assert not server.poll(10)
            server.send_multipart([route, b"", json.dumps(dict(request_id=int(rid), status="ok", raw="open")).encode()])
            observer.drain(1, 21)
        finally:
            observer.close(1, 21)
    rows = list(csv.DictReader((capture.directory/"qwen_observations.csv").read_text().splitlines()))
    assert [r["status"] for r in rows] == ["superseded_by_terminal", "ok"]
