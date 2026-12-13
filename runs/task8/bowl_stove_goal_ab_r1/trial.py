"""Compare direct, Qwen-planned and hand-planned compound instructions in LIBERO."""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import zmq
from scipy.spatial.transform import Rotation
from edgevla_runtime import load_runtime_config
from libero_simulator.environment import LiberoSimulator
from libero_simulator.action_executor.prefix_executor import PrefixExecutor
from libero_simulator.observation import ObservationSerializer
from libero_simulator.proto.action_chunk_pb2 import ActionChunk

from goals import GOALS, achieved, rule_plan

parser = argparse.ArgumentParser()
parser.add_argument("--condition", choices=GOALS, required=True)
parser.add_argument("--config", required=True)
parser.add_argument("--arm", choices=("direct", "qwen", "fixed", "rule", "guarded"), required=True)
parser.add_argument("--init", type=int, required=True)
parser.add_argument("--frozen-input", type=Path, help="Independent goal and model reply for a matched trial")
args = parser.parse_args()
frozen = json.loads(args.frozen_input.read_text()) if args.frozen_input else None
if args.arm == "guarded" and frozen is None:
    parser.error("guarded comparison needs a frozen input")
cfg = load_runtime_config(args.config)
directory = cfg.metrics_path("libero").parent
directory.mkdir(parents=True, exist_ok=True)
goal = frozen["text"] if frozen else GOALS[args.condition]
skills = {"STORE":"open the top drawer and put the bowl inside", "STOVE":"turn on the stove"}
sim = LiberoSimulator(smolvla_observation=True)
obs = sim.reset(task_id=3, init_state_id=args.init, seed=0)
physics = sim.env.sim
site = sim.env.env.robots[0].eef_site_id
home = physics.data.site_xpos[site].copy()
home_rot = Rotation.from_matrix(physics.data.site_xmat[site].reshape(3,3).copy())
first = {"bowl": None, "stove": None}
total = 0


def state():
    return dict(bowl=bool(sim.env.check_success()), stove=bool(sim.env.env._eval_predicate(["turnon","flat_stove_1"])))


def apply(action):
    global total
    sim.step(action)
    total += 1
    for name, value in state().items():
        if value and first[name] is None:
            first[name] = total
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

    return observation


start = state()
assert not any(start.values())
net=cfg.data["transport"]
with zmq.Context() as ctx, ctx.socket(zmq.REQ) as control, ctx.socket(zmq.PUB) as pub, ctx.socket(zmq.SUB) as sub:
    control.connect(cfg.ready_connect_endpoint if hasattr(cfg,"ready_connect_endpoint") else
                    f"tcp://{net['spark']['host']}:{net['spark']['ready_port']}")
    pub.connect(net["ipc"]["observations"])
    sub.setsockopt(zmq.SUBSCRIBE,b"")
    sub.connect(net["ipc"]["actions"])
    raw = None
    if args.arm in ("qwen","guarded"):
        if frozen:
            raw = frozen["raw"]
        else:
            control.send_multipart([b"supervise.v1",json.dumps(dict(goal=goal,**start)).encode()])
            assert control.poll(30000)
            raw = control.recv_string()
        plan = [s.strip() for s in raw.split(",")]
        if plan not in (["STORE"], ["STORE", "STOVE"]):
            plan = []
        if args.arm == "guarded":
            from guard import guarded_plan
            plan = guarded_plan(goal, plan)
    elif args.arm == "rule":
        plan = rule_plan(goal)
    elif args.arm == "fixed":
        plan = ["STORE","STOVE"]
    else:
        skills["DIRECT"] = goal
        plan = ["DIRECT"]
    def segment_finished(skill):
        if skill == "DIRECT":
            return achieved(args.condition, state(), first)
        return state()["bowl"] if skill == "STORE" else all(state().values())

    result = dict(condition=args.condition, goal=goal, arm=args.arm, init_state_id=args.init, seed=0, initial=start,
                  budget=500, raw=raw, plan=plan, dispatched=[])
    seq=0
    for skill in plan:
        if skill=="STOVE":
            if total + 70 >= 500:
                break
            obs=retreat()
            result["retreat_steps"]=70
        ex=PrefixExecutor(0.7,0.001)
        step=0
        stop=time.monotonic()+90
        retry=0
        while total<500 and time.monotonic()<stop:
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
                if segment_finished(skill):
                    break
            time.sleep(max(0,0.1-(time.monotonic()-tick)))
        result["dispatched"][-1].update(steps=step,end=state())
        if not segment_finished(skill):
            break
    success = achieved(args.condition, state(), first)
    result.update(final=state(), first=first, total_steps=total, policy_observations=seq, success=success)
    (directory/"result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print(json.dumps(result), flush=True)
sim.env.close()
