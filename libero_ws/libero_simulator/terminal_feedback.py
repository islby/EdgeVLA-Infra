"""Retain final outcomes across disconnects and retry before the next episode."""
import json
from uuid import uuid4

import zmq
from edgevla_runtime.terminal_event import store_event, sync_directory


class TerminalOutbox:
    def __init__(self, context, endpoint, directory, timeout_s):
        self.context = context
        self.endpoint = endpoint
        self.directory = directory
        self.timeout_ms = max(1, round(timeout_s * 1000))

    def enqueue(self, episode, step, outcome, image):
        event = dict(event_id=uuid4().hex, episode_id=episode, step=step, outcome=outcome, image=image)
        store_event(self.directory, event, ".pending")
        return event

    def flush(self):
        for path in sorted(self.directory.glob("*.pending")):
            event = json.loads(path.read_text())
            with self.context.socket(zmq.REQ) as socket:
                socket.setsockopt(zmq.LINGER, 0)
                socket.connect(self.endpoint)
                socket.send_multipart([b"terminal.v1", json.dumps(event).encode()])
                if not socket.poll(self.timeout_ms):
                    raise TimeoutError(f"Terminal ACK timed out; retry retained at {path}")
                reply = socket.recv_json()
                if reply != dict(status="stored", event_id=event["event_id"], episode_id=event["episode_id"]):
                    raise ValueError(f"Invalid terminal ACK; retry retained at {path}")
            path.replace(path.with_suffix(".acked"))
            sync_directory(self.directory)
