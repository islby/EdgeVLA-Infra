"""Ubuntu control-step and wall-clock measurements for a SmolVLA episode."""
import csv


def _append_rows(path, header, rows):
    with path.open("a", newline="") as stream:
        writer = csv.writer(stream)
        if stream.tell() == 0:
            writer.writerow(header)
        writer.writerows(rows)


class AsyncEpisodeMetrics:
    def __init__(self, episode):
        self.episode = episode
        self.replies = []
        self.wait_start = None
        self.first_action = True
        self.startup_seconds = 0.0
        self.underflow_seconds = 0.0
        self.underflow_count = 0

    def record_reply(self, obs_id, step, elapsed, overlap):
        self.replies.append((self.episode, obs_id, step - elapsed, step, elapsed, overlap))

    def record_empty_tick(self, now):
        if self.wait_start is None:
            self.wait_start = now
            if not self.first_action:
                self.underflow_count += 1

    def _end_wait(self, now):
        if self.wait_start is None:
            return
        duration = now - self.wait_start
        if self.first_action:
            self.startup_seconds += duration
        else:
            self.underflow_seconds += duration
        self.wait_start = None

    def record_action_tick(self, now):
        self._end_wait(now)
        self.first_action = False

    def save(self, directory, step, status, now):
        self._end_wait(now)
        _append_rows(directory / "libero_replies.csv",
                     ("episode", "obs_id", "request_step", "reply_step", "elapsed_steps", "overlap"),
                     self.replies)
        _append_rows(directory / "libero_waits.csv",
                     ("episode", "total_steps", "status", "startup_wait_ms",
                      "underflow_count", "underflow_wait_ms"),
                     [(self.episode, step, status, round(self.startup_seconds * 1000, 3),
                       self.underflow_count, round(self.underflow_seconds * 1000, 3))])
