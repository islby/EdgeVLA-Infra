"""Paced Ubuntu replay against production Spark ROUTERs; stop execution when the queue is empty."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
from time import monotonic as clock, sleep

import numpy as np
import yaml
import zmq
from libero_simulator.action_executor.prefix_executor import PrefixExecutor
from libero_simulator.proto.action_chunk_pb2 import ActionChunk
from control_pb2 import Hello, Ready

parser = argparse.ArgumentParser()
parser.add_argument("config", type=Path)
parser.add_argument("inputs", type=Path)
parser.add_argument("output", type=Path)
parser.add_argument("--sweep", action="store_true", help="Compare refill and queue gates independently")
args = parser.parse_args()
network = yaml.safe_load(args.config.read_text())["transport"]["spark"]
ctx = zmq.Context()
policy, vision, ready = [ctx.socket(t) for t in (zmq.DEALER, zmq.DEALER, zmq.REQ)]
for sock, port in ((policy,"port"), (vision,"ready_port"), (ready,"ready_port")):
    sock.connect(f"tcp://{network['host']}:{network[port]}")
ready.send(Hello(client_name="arbiter_replay",protocol_version=1).SerializeToString())
assert ready.poll(10000)
metadata = Ready.FromString(ready.recv())
assert metadata.policy_name == "smolvla" and metadata.action_step_ns == 100000000
session = metadata.session_id.encode()
payloads = {f.name:f.read_bytes() for f in args.inputs.iterdir()}
assert len(payloads) == 56
args.output.mkdir(exist_ok=True)
(args.output/"hashes.json").write_text(json.dumps({k:hashlib.sha256(v).hexdigest() for k,v in sorted(payloads.items())},indent=2))


# (minimum queued actions, require no outstanding refill)
gates = {"immediate": (0, False), "idle": (0, True), "only8": (8, False),
         "both4": (4, True), "both6": (6, True), "both8": (8, True), "buffer": (8, True)}
def run(mode, name, steps=160):
    ex = PrefixExecutor(0.7,0.001)
    p_rows, v_rows = [], []
    pending_v = deque()
    active_v = None
    next_p = next_v = step = 0
    start = tick = clock()
    wait_start = None
    startup = underflow = 0.
    empty_periods = 0
    while step < steps or active_v is not None or pending_v or ex.pending_id is not None:
        now = clock()
        if now-start > steps*.1+30:
            raise TimeoutError((name,step,len(ex.actions),next_p,next_v))
        if policy.poll(0):
            reply_session, body = policy.recv_multipart()
            assert reply_session == session
            chunk = ActionChunk.FromString(body)
            assert ex.accepts(chunk.observation_id) and chunk.horizon == 10 and chunk.action_dim == 7
            elapsed, _ = ex.merge_reply(np.array(chunk.actions).reshape(10,7),step)
            p_rows.append(dict(index=chunk.observation_id,rtt_ms=1000*(clock()-p_start),
                               pipeline_ms=chunk.inference_duration_ns/1e6,elapsed_steps=elapsed))
        if vision.poll(0):
            _, data = vision.recv_multipart()
            reply = json.loads(data)
            assert active_v and reply['status']=='ok' and reply['request_id']==active_v['capture']+1
            active_v.update(reply=step,decision_ms=reply['decision_ms'],answer=reply['raw'])
            v_rows.append(active_v)
            active_v = None
        if next_p <= step and next_p < steps and ex.pending_id is None:
            ex.begin_request(next_p//4+1, step, np.zeros(7))
            p_start = clock()
            policy.send_multipart([session,payloads[f"p{next_p}"]])
            next_p += 4
        if next_v <= step and next_v < steps:
            if mode != 'off':
                pending_v.append(next_v)
            next_v += 10
        if pending_v and active_v is None:
            threshold, require_idle = gates[mode]
            admitted = len(ex.actions) >= threshold and (not require_idle or ex.pending_id is None)
        else:
            admitted = False
        if admitted:
            capture = pending_v.popleft()
            vision.send_multipart([b"", b"observe.v2",str(capture+1).encode(),
                                   b"open_top_drawer_and_put_bowl_inside",payloads[f"v{capture}"]])
            active_v = dict(capture=capture,dispatch=step,remaining=len(ex.actions), refill_pending=ex.pending_id is not None)
        if step < steps and now >= tick:
            tick = now+.1
            if ex.get_next_action() is None:
                if wait_start is None:
                    wait_start = now
                    empty_periods += int(step>0)
            else:
                if wait_start is not None:
                    if step == 0:
                        startup += now-wait_start
                    else:
                        underflow += now-wait_start
                    wait_start = None
                step += 1
        sleep(.001)
    assert len(p_rows)==steps//4 and len(v_rows)==(0 if mode=='off' else steps//10)
    result=dict(mode=mode,steps=steps,startup_ms=startup*1000,underflow_ms=underflow*1000,
                empty_periods=empty_periods, policy=p_rows, vision=v_rows)
    (args.output/f"{name}.json").write_text(json.dumps(result,indent=2))
    print(name,len(p_rows),len(v_rows),round(underflow*1000),flush=True)


run('immediate','warmup',20)
if args.sweep:
    modes = ["off", "immediate", "idle", "only8", "both4", "both6", "both8"]
    orders = [modes, modes[3:] + modes[:3], list(reversed(modes))]
else:
    orders = [('off','immediate','buffer'),('immediate','buffer','off'),('buffer','off','immediate')]
for block, order in enumerate(orders, 1):
    for mode in order:
        run(mode, f"{block}_{mode}")
