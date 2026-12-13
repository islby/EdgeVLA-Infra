"""Exercise terminal handling when the START handshake ends before motion."""
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

from libero_simulator import simulator_runner as runner


@pytest.mark.parametrize("error,outcome", [(runner.AgentAborted("rejected"),"terminated"),
                                          (TimeoutError("START timeout"),"timeout")])
def test_early_end_queues_feedback_without_an_observer(tmp_path, monkeypatch, error, outcome):
    config = Path(__file__).resolve().parents[2] / "config/closed_loop_smolvla.yaml"
    cfg = yaml.safe_load(config.read_text())
    cfg["libero"].update(qwen_observer=False, agent_capture_every=None, show_gui=False)
    cfg["metrics"]["directory"] = str(tmp_path)
    path = tmp_path/"config.yaml"
    path.write_text(yaml.safe_dump(cfg))

    class Simulator:
        task_instruction = "open the middle drawer of the cabinet"
        env = None

        def __init__(self, **kwargs):
            pass

        def reset(self, **kwargs):
            image = np.zeros((8,8,3),dtype=np.uint8)
            return dict(state=np.zeros(8), image_main=image, image_wrist=image)

    events = []
    def fail(client):
        raise error

    monkeypatch.setattr(sys, "argv", ["runner","--config",str(path)])
    monkeypatch.setattr(runner, "LiberoSimulator", Simulator)
    monkeypatch.setattr(runner.AgentClient, "request_start", lambda *args, **kwargs: None)
    monkeypatch.setattr(runner.AgentClient, "poll_start", fail)
    monkeypatch.setattr(runner.TerminalOutbox, "flush", lambda self: events.append("flush"))
    monkeypatch.setattr(runner.TerminalOutbox, "enqueue", lambda self,*args: events.append(args))
    if isinstance(error,TimeoutError):
        with pytest.raises(TimeoutError,match="START timeout"):
            runner.main()
    else:
        runner.main()
    assert events == ["flush",(1,0,outcome,""),"flush"]
