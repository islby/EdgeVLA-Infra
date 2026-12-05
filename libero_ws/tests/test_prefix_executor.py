from libero_simulator.action_executor.prefix_executor import PrefixExecutor


def test_prefix_order_and_reset():
    executor = PrefixExecutor()
    assert executor.get_next_action() is None
    executor.pending_id = 11
    assert not executor.accepts(10)
    assert executor.accepts(11)
    executor.push_chunk(range(10))
    assert not executor.accepts(11)
    assert [executor.get_next_action() for _ in range(10)] == list(range(10))
    assert executor.get_next_action() is None
    executor.pending_id = 12
    executor.clear()
    assert not executor.accepts(12)
