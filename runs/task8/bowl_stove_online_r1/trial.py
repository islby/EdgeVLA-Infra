"""Run the fixed STORE → STOVE acceptance task against real Spark and ROS services."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import zmq
from scipy.spatial.transform import Rotation
from edgevla_runtime import load_runtime_config
from libero_simulator.order_guard import assess
from libero_simulator.environment import LiberoSimulator
from libero_simulator.action_executor.prefix_executor import PrefixExecutor
from libero_simulator.observation import ObservationSerializer
from libero_simulator.proto.action_chunk_pb2 import ActionChunk

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
parser.add_argument("--goal", default="先把桌上的碗收进柜子最上面的抽屉，然后打开炉灶。")
parser.add_argument("--case", choices=("empty", "partial", "complete"))
args = parser.parse_args()
cfg = load_runtime_config(args.config)
case = args.case or cfg.data["experiment"]["name"]
directory = cfg.metrics_path("libero").parent
directory.mkdir(parents=True, exist_ok=True)
goal = args.goal
skills = {"STORE":"open the top drawer and put the bowl inside", "STOVE":"turn on the stove"}
sim = LiberoSimulator(smolvla_observation=True)
obs = sim.reset(task_id=3, init_state_id=1, seed=0)
physics = sim.env.sim
site = sim.env.env.robots[0].eef_site_id
home = physics.data.site_xpos[site].copy()
home_rot = Rotation.from_matrix(physics.data.site_xmat[site].reshape(3,3).copy())
actions = []


def state():
    return dict(bowl=bool(sim.env.check_success()), stove=bool(sim.env.env._eval_predicate(["turnon","flat_stove_1"])))


def apply(action):
    sim.step(action)
    actions.append(action.copy())
    return sim.get_observation()


def retreat():
    lift = physics.data.site_xpos[site].copy()
    lift[2] += 0.12
    for tick in range(70):
        action = np.zeros(7)
        action[-1] = -1
        if tick >= 6:
            target = lift if tick < 25 else home
            action[:3] = np.clip((target-physics.data.site_xpos[site])/0.05,-0.35,0.35)
        if tick >= 25:
            orientation = Rotation.from_matrix(physics.data.site_xmat[site].reshape(3,3).copy())
            action[3:6] = np.clip((home_rot*orientation.inv()).as_rotvec()/0.5,-0.3,0.3)
        observation = apply(action)
    assert state()["bowl"]
    return observation


if case != "empty":
    snap = (Path(__file__).resolve().parents[1]/"reverse_drawers_r1/placement_0.npz"
            if case=="partial" else directory.parent/"finished_state.npz")
    with np.load(snap) as archive:
        for a in archive["actions"]:
            obs = apply(a)
        np.testing.assert_array_equal(physics.get_state().flatten(), archive["physics"])
        for key in obs:
            np.testing.assert_array_equal(obs[key],archive[key])
start = state()
assert (start["bowl"],start["stove"]) == {"empty":(False,False),"partial":(True,False),"complete":(True,True)}[case]
net=cfg.data["transport"]
with zmq.Context() as ctx, ctx.socket(zmq.REQ) as control, ctx.socket(zmq.PUB) as pub, ctx.socket(zmq.SUB) as sub:
    control.connect(cfg.ready_connect_endpoint if hasattr(cfg,"ready_connect_endpoint") else
                    f"tcp://{net['spark']['host']}:{net['spark']['ready_port']}")
    pub.connect(net["ipc"]["observations"])
    sub.setsockopt(zmq.SUBSCRIBE,b"")
    sub.connect(net["ipc"]["actions"])
    control.send_multipart([b"supervise.v1",json.dumps(dict(goal=goal,**start)).encode()])
    assert control.poll(30000)
    raw = control.recv_string()
    check = assess(goal, raw, start["bowl"], start["stove"])
    accepted = check["decision"] == "accepted"
    if check["decision"] == "clarify":
        print("请确认技能顺序：先收碗还是先开炉？", flush=True)
    elif check["decision"] == "unsupported_order":
        print("当前执行器只支持先收碗再开炉。是否同意更改顺序？", flush=True)
    result = dict(goal=goal, initial=start, raw=raw, **check, accepted=accepted, dispatched=[])
    seq=0
    for skill in check["dispatch"] or []:
        if skill=="STOVE":
            obs=retreat()
            result["retreat_steps"]=70
        ex=PrefixExecutor(0.7,0.001)
        step=0
        stop=time.monotonic()+90
        retry=0
        while step<500 and time.monotonic()<stop:
            tick=time.monotonic()
            while sub.poll(0):
                chunk=ActionChunk.FromString(sub.recv())
                if ex.accepts(chunk.header.message_id):
                    assert chunk.action_step_ns==cfg.action_step_ns and chunk.action_dim==7
                    ex.merge_reply(np.array(chunk.actions).reshape(chunk.horizon,7),step)
            if ex.needs_observation(obs["joint_positions"]):
                seq+=1
                ex.begin_request(seq,step,obs["joint_positions"])
                payload=ObservationSerializer.serialize(obs,seq,time.monotonic_ns(),skills[skill],80)
                retry=0
            if ex.pending_id is not None and tick>=retry:
                pub.send(payload)
                retry=tick+1
                if step==0 and not any(r["skill"]==skill for r in result["dispatched"]):
                    result["dispatched"].append(dict(skill=skill,first_obs_id=seq))
            action=ex.get_next_action()
            if action is not None:
                obs=apply(action)
                step+=1
                if state()["bowl" if skill=="STORE" else "stove"]:
                    break
            time.sleep(max(0,0.1-(time.monotonic()-tick)))
        result["dispatched"][-1].update(steps=step,end=state())
        if not state()["bowl" if skill=="STORE" else "stove"]:
            break
    result.update(final=state(),policy_observations=seq,success=accepted and all(state().values()))
    if result["success"] and case!="complete":
        np.savez_compressed(directory.parent/"finished_state.npz",actions=actions,physics=physics.get_state().flatten(),**obs)
    (directory/"result.json").write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False),flush=True)
sim.env.close()
