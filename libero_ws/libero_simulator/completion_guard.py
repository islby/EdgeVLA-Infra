"""Review a terminal proposal against the two live LIBERO Goal 3 predicates."""
import json
import zmq


def review(context, spark, timeout_s, episode, step, deadline, predicates):
    request = dict(goal="keep bowl in top drawer and open middle drawer", **predicates,
                   elapsed_steps=step, deadline_steps=deadline, retries_remaining=0)
    with context.socket(zmq.REQ) as sock:
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(f"tcp://{spark['host']}:{spark['ready_port']}")
        sock.send_multipart([b"supervise.v1", json.dumps(request).encode()])
        proposal = "TIMEOUT"
        if sock.poll(int(1000 * timeout_s)):
            proposal = sock.recv().decode(errors="replace").strip().upper()
    missing = [key for key, value in predicates.items() if not value]
    return dict(episode=episode, step=step, predicates=predicates, proposal=proposal,
                missing=missing, decision="ABORT" if missing else "FINISH")
