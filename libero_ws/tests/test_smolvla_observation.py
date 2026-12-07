import numpy as np
import pytest

from libero_simulator.environment import LiberoSimulator


@pytest.fixture(scope="module")
def top_drawer_start():
    sim = LiberoSimulator(smolvla_observation=True)
    try:
        packet = sim.reset(task_id=3, init_state_id=1, seed=0)
        yield sim, packet
    finally:
        if sim.env is not None:
            sim.env.close()


def test_reset_returns_settled_observation(top_drawer_start):
    sim, packet = top_drawer_start
    bowl_z = sim.env.sim.data.get_body_xpos("akita_black_bowl_1_main")[2]
    assert bowl_z == pytest.approx(0.8984, abs=0.001)
    np.testing.assert_allclose(packet["state"][-2:], [0.03872, -0.03872], atol=0.001)


def test_state_keeps_libero_quaternion_branch(top_drawer_start):
    sim, packet = top_drawer_start
    quat = sim.env.env._get_observations()["robot0_eef_quat"]
    assert quat[3] < 0  # The two axis-angle conventions diverge here.
    angle = 2 * np.arccos(quat[3])
    expected = quat[:3] * (angle / np.linalg.norm(quat[:3]))
    np.testing.assert_allclose(packet["state"][3:6], expected, atol=1e-5)
