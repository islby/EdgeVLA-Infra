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
        self.skill_id = None
        self.interval = None
        self.open_steps = set()
        self.phase_confirmed = False
        self.phase_path = directory / "phases.csv"
        self.sequence = 0
        self.pending = {}
        self.file = (directory / "qwen_observations.csv").open("x", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["request_id", "episode_id", "capture_step", "image", "status",
                              "raw", "decision_ms", "rtt_ms", "reply_episode_id", "reply_step"])

    def start_skill(self, skill_id, interval):
        self.skill_id = skill_id
        self.interval = interval
        self.open_steps.clear()
        self.phase_confirmed = False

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
                tag = b"observe.v2" if self.skill_id else b"observe.v1"
                body = [b"", tag, str(request_id).encode()]
                if self.skill_id:
                    body.append(self.skill_id.encode())
                self.socket.send_multipart(body + [payload],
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
                if (self.skill_id and not self.phase_confirmed and episode == key[1] and
                        status == "ok" and result.get("raw", "").strip().lower().rstrip(".") == "open"):
                    capture = key[2]
                    self.open_steps.add(capture)
                    for first in (capture - self.interval, capture):
                        if first in self.open_steps and first + self.interval in self.open_steps:
                            self.phase_confirmed = True
                            with self.phase_path.open("a", newline="") as stream:
                                writer = csv.writer(stream)
                                if stream.tell() == 0:
                                    writer.writerow(["episode_id", "skill_id", "phase", "capture_first", "capture_second", "reply_step"])
                                writer.writerow([episode, self.skill_id, "drawer_open", first, first + self.interval, step])
                            break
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
