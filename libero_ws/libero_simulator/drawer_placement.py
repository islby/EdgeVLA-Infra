"""Prepare the Task 8 drawer-pair scene for a direct SmolVLA skill trial."""
import csv

import numpy as np

INSTRUCTION = "put the black bowl in the middle drawer of the cabinet"
BOWL = "akita_black_bowl_1"
REGION = "wooden_cabinet_1_middle_region"
JOINT = "wooden_cabinet_1_middle_level"


def prepare_preopened_drawer(wrapper):
    env = wrapper.env
    sim = wrapper.sim
    goal = env.parsed_problem["goal_state"]
    if list(map(list, goal)) != [["open", REGION]]:
        raise ValueError(f"Expected LIBERO middle-drawer starting scene, got {goal}")
    # Reproduce the object positions of drawer_pair_r2 before extending the drawer.
    for name, dx, dy in ((BOWL, -0.10, 0.09), ("plate_1", 0.19, 0.0)):
        body = sim.model.body_name2id(name + "_main")
        adr = sim.model.jnt_qposadr[sim.model.body_jntadr[body]]
        sim.data.qpos[adr:adr + 2] += (dx, dy)
    address = sim.model.get_joint_qpos_addr(JOINT)
    for qpos in np.linspace(0, -0.15, 61):
        sim.data.qpos[address] = qpos
        sim.forward()
        for contact in sim.data.contact[:sim.data.ncon]:
            bodies = [sim.model.body_id2name(sim.model.geom_bodyid[g])
                      for g in (contact.geom1, contact.geom2)]
            if any("cabinet_middle" in body for body in bodies):
                raise ValueError(f"Obstructed drawer sweep at {qpos}: {bodies}")
    if not wrapper.check_success():
        raise ValueError("Drawer did not reach its open position")
    env.parsed_problem["goal_state"] = [["in", BOWL, REGION]]
    if wrapper.check_success():
        raise ValueError("Bowl already inside drawer at reset")
    env._get_observations(force_update=True)


class PlacementTrace:
    """Local evaluation only. Store positions in the simulator's world frame."""
    def __init__(self, directory):
        self.stream = (directory / "placement_trace.csv").open("x", newline="")
        self.writer = csv.writer(self.stream)
        self.writer.writerow(["episode", "step", "bowl_x_m", "bowl_y_m", "bowl_z_m",
                              "drawer_x_m", "drawer_y_m", "drawer_z_m", "bowl_in_drawer"])

    def record(self, wrapper, episode, step):
        sim = wrapper.sim
        bowl = sim.data.get_body_xpos(BOWL + "_main")
        target = sim.data.get_site_xpos(REGION)
        self.writer.writerow([episode, step, *bowl, *target, int(wrapper.check_success())])

    def close(self):
        self.stream.close()
