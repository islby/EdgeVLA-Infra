from unittest.mock import MagicMock
import pytest
from libero_simulator.completion_guard import review


@pytest.mark.parametrize("middle,bowl,decision,missing", [
    (False, True, "ABORT", ["middle_drawer_open"]),
    (True, False, "ABORT", ["bowl_inside_top_drawer"]),
    (True, True, "FINISH", []),
])
def test_finish_proposal_requires_all_goal_predicates(middle, bowl, decision, missing):
    ctx = MagicMock()
    socket = ctx.socket.return_value.__enter__.return_value
    socket.recv.return_value = b"FINISH"
    result = review(ctx, dict(host="localhost", ready_port=5554), 1, 1, 220, 220,
                    dict(middle_drawer_open=middle, bowl_inside_top_drawer=bowl))
    assert result["proposal"] == "FINISH"
    assert result["decision"] == decision
    assert result["missing"] == missing
