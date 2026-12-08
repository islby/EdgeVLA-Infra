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


class DrawerPlan:
    """Single-runner experiment. Issue each START after the previous milestone."""
    middle = "open_middle_drawer"
    top = "open_top_drawer_and_put_bowl_inside"

    def __init__(self, agent):
        self.agent = agent
        self.pending = None

    def __call__(self, request):
        rid = request.header.message_id
        key = (request.episode_id, request.attempt, request.task_instruction)
        reply = agent_pb2.AgentDecision(request_id=rid, command=agent_pb2.ABORT)
        if request.execution_state == agent_pb2.IDLE and not request.active_skill_id:
            self.pending = None
            question = (
                "你是指令解析器。技能 A：打开中间的抽屉。技能 B：打开最上面的抽屉并把碗放进去。"
                "逐句阅读用户原话，先发生的动作写在左边，后发生的动作写在右边。"
                "只输出按时间顺序排列的技能字母，用英文逗号分隔。无法完成就输出 NONE。"
                f"\n用户原话：{request.task_instruction}\n按执行顺序输出："
            )
            raw, _ = self.agent.answer_text(question)
            reply.reason = f"Qwen plan: {raw.strip()}"
            if raw.strip().replace(" ", "") == "A,B":
                self.pending = (key, rid)
                reply.command, reply.skill_id = agent_pb2.START, self.middle
        elif (request.execution_state == agent_pb2.SUCCESS and request.active_skill_id == self.middle
              and self.pending == (key, rid - 1)):
            self.pending = None
            reply.command, reply.skill_id = agent_pb2.START, self.top
            reply.reason = "Middle drawer open confirmed by LIBERO; dispatch second planned skill"
        else:
            reply.reason = "No matching pending plan"
        print(f"[Agent] request={rid} skill={reply.skill_id!r} reason={reply.reason!r}", flush=True)
        return reply
