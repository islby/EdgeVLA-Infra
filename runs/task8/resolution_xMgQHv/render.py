import json
from pathlib import Path
import cv2
import numpy as np
from libero_simulator.environment import LiberoSimulator
from libero_simulator.observation import ObservationSerializer
from libero_simulator.proto.observation_pb2 import RobotObservation

out = Path('/tmp/diag-drawer-preview')
source = Path('runs/task8/drawer_pair_r2')
goal = 'Put the black bowl in the middle drawer of the cabinet.'
env = LiberoSimulator(smolvla_observation=True)
env.reset(task_id=0, init_state_id=0, seed=0)
try:
    wrapper = env.env
    sim = wrapper.sim
    joint = 'wooden_cabinet_1_middle_level'
    address = sim.model.get_joint_qpos_addr(joint)
    # Move both tabletop objects sideways before either exposure.
    shifts = {"akita_black_bowl_1": -0.10, "plate_1": 0.19}
    for name, shift in shifts.items():
        bid = sim.model.body_name2id(name + "_main")
        jid = sim.model.body_jntadr[bid]
        adr = sim.model.jnt_qposadr[jid]
        sim.data.qpos[adr] += shift
        if name == "akita_black_bowl_1":
            sim.data.qpos[adr+1] += 0.09
    def validate_contacts():
        for c in sim.data.contact[:sim.data.ncon]:
            bodies = [sim.model.body_id2name(sim.model.geom_bodyid[g]) for g in (c.geom1,c.geom2)]
            if any("cabinet_middle" in b for b in bodies):
                raise ValueError((bodies,c.dist))
            if any(b in ("plate_1_main", "akita_black_bowl_1_main") for b in bodies):
                if not any("table" in b or "world" == b for b in bodies):
                    raise ValueError((bodies,c.dist))
    for q in np.linspace(0,-0.15,61):
        sim.data.qpos[address] = q
        sim.forward()
        validate_contacts()
    sim.data.qpos[address] = 0.
    sim.forward()
    initial = sim.data.qpos.copy()
    bowl_id = sim.model.body_name2id('akita_black_bowl_1_main')
    bowl = sim.data.body_xpos[bowl_id].copy()
    from scipy.spatial.transform import Rotation
    cam = sim.model.camera_name2id('agentview')
    assert sim.model.cam_bodyid[cam] == 0
    original_pose = sim.model.cam_pos[cam].copy(), sim.model.cam_quat[cam].copy()
    eye = np.array([0.30, 0.24, 1.33])
    target = np.array([0.02,-0.18,1.005])
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross([0,0,1],back)
    right /= np.linalg.norm(right)
    rotation = np.column_stack([right,np.cross(back,right),back])
    quat = np.roll(Rotation.from_matrix(rotation).as_quat(),1)
    records = []
    views = {}
    for number, (key, label, value, skill) in enumerate([
        ('sample_a', 'closed', initial[address], 'open_middle_drawer'),
        ('sample_b', 'open', -0.15, 'place_black_bowl_in_middle_drawer')], 1):
        sim.model.cam_pos[cam],sim.model.cam_quat[cam] = original_pose
        sim.data.qpos[address] = value
        sim.forward()
        wrapper._update_observables(force=True)
        assert bool(wrapper.check_success()) == (label == 'open')
        np.testing.assert_array_equal(sim.data.body_xpos[bowl_id], bowl)
        np.testing.assert_array_equal(np.delete(sim.data.qpos,address), np.delete(initial,address))
        obs = env.get_observation()
        if number == 1:
            state = obs['state'].copy()
        np.testing.assert_array_equal(obs['state'], state)
        payload = ObservationSerializer.serialize(obs,number,0,task_instruction=goal,jpeg_quality=80)
        assert (source/key/'observation.pb').read_bytes() == payload, key
        sim.model.cam_pos[cam] = eye
        sim.model.cam_quat[cam] = quat
        sim.forward()
        wrapper._update_observables(force=True)
        new_obs = env.get_observation()
        np.testing.assert_array_equal(obs['image_wrist'],new_obs['image_wrist'])
        np.testing.assert_array_equal(obs['state'],new_obs['state'])
        payload = ObservationSerializer.serialize(new_obs,number,0,task_instruction=goal,jpeg_quality=80)
        msg = RobotObservation.FromString(payload)
        assert payload == (Path("runs/task8/drawer_pair_oblique_r1")/key/"observation.pb").read_bytes()
        for size in (256,768):
            im=sim.render(camera_name="agentview",width=size,height=size)
            if size==256:
                for fy in (1,-1):
                    for fx in (1,-1):
                        if np.array_equal(im[::fy,::fx],new_obs["image_main"]):
                            flip=(fy,fx)
                print("match",flip)
            im=im[::flip[0],::flip[1]]
            dest=Path("/tmp/drawer-res-probe")/f"{key}_{size}.jpg"
            assert cv2.imwrite(str(dest),cv2.cvtColor(im,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,80])
            if size==256:
                assert dest.read_bytes()==(Path("runs/task8/drawer_pair_oblique_r1")/key/"camera_main.jpg").read_bytes()
finally:
    wrapper.close()
