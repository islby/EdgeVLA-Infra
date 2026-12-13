"""Nonblocking, log-only camera_agent client on the Spark control endpoint."""
import csv
import json
import time

import zmq

from libero_simulator.proto.observation_pb2 import ImageFrame


class DrawerObserver:
    def __init__(self, context, endpoint, directory, timeout_s, min_actions=0, defer_during_refill=None):
        self.socket = context.socket(zmq.DEALER)
        self.socket.connect(endpoint)
        self.min_actions = min_actions
        self.buffered = bool(min_actions) or defer_during_refill is not None
        self.defer_during_refill = bool(min_actions) if defer_during_refill is None else defer_during_refill
        self.deferred = None
        self.admission_path = directory / "qwen_admission.csv"
        self.gate_stats = {}
        self.timeout_s = timeout_s
        self.skill_id = None
        self.interval = None
        self.open_steps = {}
        self.phase_confirmed = False
        self.phase_path = directory / "phases.csv"
        self.sequence = 0
        self.pending = {}
        self.file = (directory / "qwen_observations.csv").open("x", newline="")
        self.writer = csv.writer(self.file)
        self.writer.writerow(["request_id", "episode_id", "capture_step", "image", "status",
                              "raw", "decision_ms", "rtt_ms", "reply_episode_id", "reply_step", "dispatch_step", "remaining_at_dispatch", "scheduled_step"])

    def start_skill(self, skill_id, interval):
        self.discard_deferred("skill_changed")
        self.first_request_for_skill = self.sequence + 1
        self.skill_id = skill_id
        self.interval = interval
        self.open_steps.clear()
        self.phase_confirmed = False

    def submit(self, episode, step, name, jpeg, width, height):
        if self.buffered:
            self.schedule(episode, step, None, (name, jpeg, width, height))
            return
        self.sequence += 1
        key = (self.sequence, episode, step, name)
        body = self._body(self.sequence, jpeg, width, height)
        if len(self.pending) >= 2 or not self._send(key, body, step, "", step):
            self._skip(key, "not_sent_busy", step)

    def schedule(self, episode, step, capture, frame=None):
        self.discard_deferred("superseded")
        self.sequence += 1
        self.deferred = self.sequence, episode, step, capture, frame
        self.gate_stats = dict(first_remaining="", refill_ticks=0, low_queue_ticks=0, vision_busy_ticks=0)

    def _record_gate(self, rid, episode, scheduled, decision):
        row = dict(request_id=rid, episode_id=episode, scheduled_step=scheduled, decision=decision, **self.gate_stats)
        with self.admission_path.open("a", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row)
            if stream.tell() == 0:
                writer.writeheader()
            writer.writerow(row)

    def _body(self, request_id, jpeg, width, height):
        frame = ImageFrame(camera_name="camera_agent", encoding="jpeg", width=width, height=height,
                           data=jpeg)
        payload = frame.SerializeToString()
        tag = b"observe.v2" if self.skill_id else b"observe.v1"
        body = [b"", tag, str(request_id).encode()]
        if self.skill_id:
            body.append(self.skill_id.encode())
        body.append(payload)
        return body

    def _skip(self, key, reason, scheduled):
        self.writer.writerow([*key, reason, "", "", "", "", "", "", "", scheduled])
        self.file.flush()

    def discard_deferred(self, reason):
        if self.deferred is not None:
            rid, episode, scheduled, capture, frame = self.deferred
            key = (rid, episode, scheduled if frame else "", frame[0] if frame else "")
            self._record_gate(rid, episode, scheduled, reason)
            self._skip(key, reason, scheduled)
            self.deferred = None

    def _send(self, key, body, step, remaining, scheduled):
        start = time.monotonic()
        try:
            self.socket.send_multipart(body, flags=zmq.NOBLOCK)
        except zmq.Again:
            return False
        self.pending[key[0]] = key, start, step, remaining, scheduled
        return True

    def dispatch(self, step, remaining, refill_pending):
        if self.deferred is None:
            return
        if self.gate_stats["first_remaining"] == "":
            self.gate_stats["first_remaining"] = remaining
        low_queue = remaining < self.min_actions
        waiting_refill = self.defer_during_refill and refill_pending
        self.gate_stats["low_queue_ticks"] += int(low_queue)
        self.gate_stats["refill_ticks"] += int(waiting_refill)
        self.gate_stats["vision_busy_ticks"] += int(bool(self.pending))
        if low_queue or waiting_refill or self.pending:
            return
        rid, episode, scheduled, capture, frame = self.deferred
        self.deferred = None
        actual = scheduled if frame is not None else step
        name, jpeg, width, height = frame if frame is not None else capture(actual)
        key = (rid, episode, actual, name)
        sent = self._send(key, self._body(rid, jpeg, width, height), step, remaining, scheduled)
        self._record_gate(rid, episode, scheduled, "sent" if sent else "not_sent_busy")
        if not sent:
            self._skip(key, "not_sent_busy", scheduled)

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
                key, start, dispatched, remaining, scheduled = pending
                status = result.get("status", "invalid_reply")
                rtt_ms = (received - start) * 1000
                raw = result.get("raw", "")
                print(f"[Agent] OBSERVE episode={key[1]} capture_step={key[2]} reply_step={step} "
                      f"status={status} answer={raw!r} rtt_ms={rtt_ms:.0f}", flush=True)
                self.writer.writerow([*key, status, raw, result.get("decision_ms", ""),
                                      rtt_ms, episode, step, dispatched, remaining, scheduled])
                self.file.flush()
                if (self.skill_id and key[0] >= self.first_request_for_skill and not self.phase_confirmed and episode == key[1] and
                        status == "ok" and result.get("raw", "").strip().lower().rstrip(".") == "open"):
                    capture = key[2]
                    self.open_steps[scheduled] = capture
                    for first in (scheduled - self.interval, scheduled):
                        if first in self.open_steps and first + self.interval in self.open_steps:
                            first, last = self.open_steps[first], self.open_steps[first + self.interval]
                            self.phase_confirmed = True
                            print(f"[Agent] PHASE episode={episode} skill={self.skill_id} phase=drawer_open "
                                  f"captures={first},{last} reply_step={step}", flush=True)
                            with self.phase_path.open("a", newline="") as stream:
                                writer = csv.writer(stream)
                                if stream.tell() == 0:
                                    writer.writerow(["episode_id", "skill_id", "phase", "capture_first", "capture_second", "reply_step"])
                                writer.writerow([episode, self.skill_id, "drawer_open", first, last, step])
                            break
        now = time.monotonic()
        for request_id, (key, start, dispatched, remaining, scheduled) in list(self.pending.items()):
            if now - start >= self.timeout_s:
                del self.pending[request_id]
                self.writer.writerow([*key, "timeout", "", "", "", "", "", dispatched, remaining, scheduled])
                self.file.flush()

    def drain(self, episode, step):
        while self.pending:
            self.socket.poll(10)
            self.poll(episode, step)

    def close(self, episode, step):
        self.discard_deferred("closed_before_dispatch")
        try:
            self.drain(episode, step)
        finally:
            self.file.close()
            self.socket.close(linger=0)
