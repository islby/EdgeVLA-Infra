import numpy as np

from libero_simulator.drawer_placement import BOWL, INSTRUCTION, JOINT, REGION
from libero_simulator.environment import LiberoSimulator


def test_preopened_drawer_scores_bowl_position():
    simulator = LiberoSimulator(smolvla_observation=True)
    try:
        simulator.reset(task_id=0, init_state_id=0, seed=0, preopened_bowl_test=True)
        wrapper = simulator.env
        sim = wrapper.sim
        assert simulator.task_instruction == INSTRUCTION
        assert np.isclose(sim.data.get_joint_qpos(JOINT), -0.15)
        assert not wrapper.check_success()
        # Positive control for the scorer only: put the bowl centre inside the target.
        body = sim.model.body_name2id(BOWL + "_main")
        adr = sim.model.jnt_qposadr[sim.model.body_jntadr[body]]
        target = sim.data.get_site_xpos(REGION).copy()
        sim.data.qpos[adr:adr + 3] += target - sim.data.body_xpos[body]
        sim.forward()
        assert wrapper.check_success()
    finally:
        if simulator.env is not None:
            simulator.env.close()
