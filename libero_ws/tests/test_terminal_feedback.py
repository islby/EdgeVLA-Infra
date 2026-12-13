import json
from threading import Thread

import pytest
import zmq

from libero_simulator.terminal_feedback import TerminalOutbox


def test_timeout_then_restart_retries_same_event_and_checks_ack(tmp_path):
    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as server:
        server.bind("inproc://feedback")
        outbox = TerminalOutbox(ctx, "inproc://feedback", tmp_path, 0.03)
        event = outbox.enqueue(2, 31, "timeout", "camera_agent/frame.jpg")
        with pytest.raises(TimeoutError):
            outbox.flush()
        assert list(tmp_path.glob("*.pending"))
        route, *_, body = server.recv_multipart()
        assert json.loads(body) == event
        def respond():
            frames = server.recv_multipart()
            assert frames[-2] == b"terminal.v1" and json.loads(frames[-1]) == event
            server.send_multipart(frames[:-2] + [json.dumps({"status":"stored","event_id":event["event_id"],
                                                              "episode_id":2}).encode()])
        thread = Thread(target=respond)
        thread.start()
        TerminalOutbox(ctx, "inproc://feedback", tmp_path, 1).flush()
        thread.join()
        assert not list(tmp_path.glob("*.pending"))
        assert len(list(tmp_path.glob("*.acked"))) == 1


def test_ack_for_other_episode_does_not_clear_outbox(tmp_path):
    with zmq.Context() as ctx, ctx.socket(zmq.ROUTER) as server:
        server.bind("inproc://wrong-terminal")
        ob = TerminalOutbox(ctx, "inproc://wrong-terminal", tmp_path, 1)
        event = ob.enqueue(1, 500, "timeout", "f.jpg")

        def respond():
            frames = server.recv_multipart()
            reply = dict(status="stored", event_id=event["event_id"], episode_id=2)
            server.send_multipart(frames[:-2] + [json.dumps(reply).encode()])

        thread = Thread(target=respond)
        thread.start()
        with pytest.raises(ValueError, match="Invalid terminal ACK"):
            ob.flush()
        thread.join()
        assert len(list(tmp_path.glob("*.pending"))) == 1
        assert not list(tmp_path.glob("*.acked"))
