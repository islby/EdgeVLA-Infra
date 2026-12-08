"""Turn a user goal and named camera images into a validated START or ABORT."""
import cv2
import numpy as np

from edgevla_runtime.skills import SKILLS
from edgevla_client.transport import agent_pb2


def decode_rgb(frame):
    if frame.encoding != "jpeg" or not frame.data:
        raise ValueError("Expected a nonempty JPEG")
    image = cv2.imdecode(np.frombuffer(frame.data, np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != (frame.height, frame.width):
        raise ValueError("Invalid image dimensions")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def select_skill(agent, request):
    decision = agent_pb2.AgentDecision(request_id=request.header.message_id, command=agent_pb2.ABORT)
    if request.execution_state != agent_pb2.IDLE or request.active_skill_id or not request.task_instruction.strip():
        decision.reason = "Expected an idle episode and a user goal"
        return decision
    cameras = {frame.camera_name: frame for frame in request.images}
    if len(request.images) != 2 or set(cameras) != {"camera_main", "camera_wrist"}:
        decision.reason = "Expected main and wrist images"
        return decision
    options = "\n".join(f"{key}: {text}" for key, text in SKILLS.items())
    question = (f"Choose a robot skill that achieves the entire user goal.\nAvailable skills:\n{options}\n"
                "If none achieves the goal, choose ABORT. "
                "Return one line: <exact skill ID or ABORT> | <short reason>.\nUser goal: "
                + request.task_instruction)
    views = [(name, decode_rgb(cameras[name])) for name in ("camera_main", "camera_wrist")]
    raw, _ = agent.answer_images(question, views)
    label, _, reason = raw.strip().partition("|")
    label = label.strip()
    print(f"[Agent] request={decision.request_id} goal={request.task_instruction!r} raw={raw!r}", flush=True)
    if label not in SKILLS and label != "ABORT":
        decision.reason = "Invalid model output"
        return decision
    if not reason.strip():
        explain = (f"User goal: {request.task_instruction}\nSelected decision: {label}\n"
                   "Explain in one short sentence why this decision matches the goal and the available skills.\n"
                   + options)
        reason, _ = agent.answer_images(explain, views)
    if label in SKILLS:
        check = (f"User request: {request.task_instruction}\nProposed robot behavior: {SKILLS[label]}\n"
                 "Does this behavior accomplish the requested goal, including the correct action, object "
                 "and destination? A different destination or a missing action means no. "
                 "Answer exactly yes or no.")
        verdict, _ = agent.answer_text(check)
        print(f"[Agent] request={decision.request_id} skill={label} goal_match={verdict!r}", flush=True)
        if verdict.strip().lower().rstrip(".") != "yes":
            decision.reason = f"Goal check rejected proposed skill: {SKILLS[label]}"
            return decision
    if reason.strip() and label in SKILLS:
        decision.command = agent_pb2.START
        decision.skill_id = label
    decision.reason = reason.strip() or "No explanation returned"
    return decision
