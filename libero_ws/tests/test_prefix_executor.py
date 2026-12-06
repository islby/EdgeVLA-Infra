import numpy as np

from libero_simulator.action_executor.prefix_executor import PrefixExecutor


def test_refill_while_running_and_merge_on_executed_steps():
    ex = PrefixExecutor(0.7, 0.001)
    joints = np.zeros(7)
    old = np.arange(10, dtype=float)
    assert ex.needs_observation(joints)
    ex.begin_request(1, 0, joints)
    assert ex.get_next_action() is None
    ex.merge_reply(old, 0)
    for step in range(3):
        assert ex.get_next_action() == step
    assert not ex.needs_observation(joints + 1)  # exactly 7/10
    assert ex.get_next_action() == 3
    assert not ex.needs_observation(joints)
    assert ex.needs_observation(joints + 1)
    ex.begin_request(2, 4, joints + 1)
    assert not ex.needs_observation(joints + 2)
    assert [ex.get_next_action(), ex.get_next_action()] == [4, 5]
    assert not ex.accepts(1) and ex.accepts(2)
    assert ex.merge_reply(old + 100, 6) == (2, 4)
    assert list(ex.actions) == [54, 55, 56, 57, 106, 107, 108, 109]
    assert not ex.accepts(2)


def test_empty_queue_forces_request_and_reset_rejects_delayed_reply():
    ex = PrefixExecutor(0.7, 0.001)
    joints = np.zeros(7)
    ex.begin_request(1, 0, joints)
    ex.merge_reply(np.arange(4), 0)
    for _ in range(4):
        ex.get_next_action()
    assert ex.needs_observation(joints)
    ex.begin_request(2, 4, joints)
    assert ex.get_next_action() is None
    assert not ex.needs_observation(joints)
    ex.clear()
    assert not ex.accepts(2)
    assert ex.needs_observation(joints)
    assert ex.last_joints is None
