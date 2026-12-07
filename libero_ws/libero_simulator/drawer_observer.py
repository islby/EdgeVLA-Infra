"""Nonblocking, log-only camera_agent client on the Spark control endpoint."""
import csv
import json
import time

import zmq

from libero_simulator.proto.observation_pb2 import ImageFrame


class DrawerObserver:
    def __init__(self, context, endpoint, directory, timeout_s):
        self.socket = context.socket(zmq.DEALER)
        self.socket.connect(endpoint)
        self.timeout_s = timeout_s
        self.sequence = 0
        self.pending = {}
        self.file = (directory / "qwen_observations.csv").open("x", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["request_id", "episode_id", "capture_step", "image", "status",
                              "raw", "decision_ms", "rtt_ms", "reply_episode_id", "reply_step"])

    def submit(self, episode, step, name, jpeg, width, height):
        self.sequence += 1
        request_id = self.sequence
        key = (request_id, episode, step, name)
        frame = ImageFrame(camera_name="camera_agent", encoding="jpeg", width=width, height=height,
                           data=jpeg)
        payload = frame.SerializeToString()
        start = time.monotonic()
        if len(self.pending) < 2:
            try:
                self.socket.send_multipart([b"", b"observe.v1", str(request_id).encode(), payload],
                                           flags=zmq.NOBLOCK)
                self.pending[request_id] = key, start
                return
            except zmq.Again:
                pass
        self.writer.writerow([*key, "not_sent_busy", "", "", "", "", ""])
        self.file.flush()

    def poll(self, episode, step):
        while self.socket.poll(0):
            frames = self.socket.recv_multipart()
            received = time.monotonic()
            if len(frames) != 2 or frames[0] != b"":
                continue
            try:
                result = json.loads(frames[1])
            except (UnicodeError, ValueError):
                continue
            if not isinstance(result, dict) or type(result.get("request_id")) is not int:
                continue
            pending = self.pending.pop(result["request_id"], None)
            if pending is not None:
                key, start = pending
                status = result.get("status", "invalid_reply")
                self.writer.writerow([*key, status, result.get("raw", ""), result.get("decision_ms", ""),
                                      (received - start) * 1000, episode, step])
                self.file.flush()
        now = time.monotonic()
        for request_id, (key, start) in list(self.pending.items()):
            if now - start >= self.timeout_s:
                del self.pending[request_id]
                self.writer.writerow([*key, "timeout", "", "", "", "", ""])
                self.file.flush()

    def close(self, episode, step):
        try:
            while self.pending:
                self.socket.poll(10)
                self.poll(episode, step)
        finally:
            self.file.close()
            self.socket.close(linger=0)
