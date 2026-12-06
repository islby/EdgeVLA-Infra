import csv

from libero_simulator.async_metrics import AsyncEpisodeMetrics


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_control_tick_metrics_and_interrupt(tmp_path):
    metrics = AsyncEpisodeMetrics(1)
    metrics.record_empty_tick(10.0)
    metrics.record_empty_tick(10.1)
    metrics.record_reply(11, 0, 0, 0)
    metrics.record_action_tick(10.2)
    metrics.record_reply(12, 5, 2, 4)
    metrics.record_empty_tick(11.0)
    metrics.record_empty_tick(11.1)
    metrics.record_action_tick(11.25)
    metrics.record_empty_tick(12.0)
    metrics.save(tmp_path, 9, "interrupted", 12.1)
    replies = read_csv(tmp_path / "libero_replies.csv")
    assert [(r["obs_id"], r["request_step"], r["reply_step"], r["elapsed_steps"])
            for r in replies] == [("11", "0", "0", "0"), ("12", "3", "5", "2")]
    second = AsyncEpisodeMetrics(2)
    second.record_action_tick(13.0)
    second.save(tmp_path, 1, "finished", 13.0)
    first, last = read_csv(tmp_path / "libero_waits.csv")
    assert first["status"] == "interrupted"
    assert float(first["startup_wait_ms"]) == 200
    assert first["underflow_count"] == "2"
    assert float(first["underflow_wait_ms"]) == 350
    assert last["episode"] == "2" and float(last["underflow_wait_ms"]) == 0
