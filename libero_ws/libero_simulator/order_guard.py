"""Order checks for the two-skill bowl/stove experiment, using explicit Chinese clauses."""
import re

STORE = "STORE"
STOVE = "STOVE"
# Match complete action clauses. Negation, extra constraints and other objects
# must not silently change the meaning of a recognized clause.
BOWL = r"(?:把|将)?(?:桌上的|那只)?碗(?:收进|收到|放进|放入|安置在)(?:柜子)?(?:的)?(?:最上面|最上|上|顶)(?:的|层)?抽屉(?:里去|里|中)?"
FIRE = r"(?:帮我)?(?:开一下|打开|开)(?:炉灶|炉子|炉)|点火|开火"
SEQUENCE = (
    (r"(?:我要做下一道菜了，)?(?:请|麻烦)?先(.+?)[，,]?(?:然后|随后|再)(.+)", False),
    (r"(.+?)这件事等一等[，,]先(.+)", True),
    (r"(?:请)?(.+?)[，,]加热之前有件事要先做[：:](.+)", True),
    (r"(炉子)留到最后[；;，,](?:请)?先(.+)", True),
    (r"(.+?)之后才(.+)", False),
)


def requested_order(goal):
    text = goal.strip().rstrip("。")
    parts = re.split(r"[。！]改一下[：:]", text)
    if len(parts) == 2:
        text = parts[-1]
    for pattern, reverse in SEQUENCE:
        match = re.fullmatch(pattern, text)
        if match:
            skills = []
            for clause in match.groups():
                if re.fullmatch(BOWL, clause):
                    skills.append(STORE)
                elif re.fullmatch(FIRE, clause) or (clause == "炉子" and "炉子留到最后" in text):
                    skills.append(STOVE)
            if set(skills) == {STORE, STOVE}:
                return skills[::-1] if reverse else skills
    return None


def assess(goal, raw, bowl, stove):
    requested = requested_order(goal)
    done = {STORE: bowl, STOVE: stove}
    supported = [s for s in done if not done[s]]
    plan = [] if raw.strip() == "DONE" else [s.strip() for s in raw.split(",")]
    skipped = [s for s in plan if done.get(s)]
    remaining = [s for s in plan if s not in skipped]
    if requested is None:
        decision = "clarify"
    elif [s for s in requested if not done[s]] != supported:
        decision = "unsupported_order"
    elif remaining != supported or len(set(plan)) != len(plan):
        decision = "plan_conflict"
    else:
        decision = "accepted"
    return dict(requested_order=requested, supported_remaining=supported, skipped=skipped,
                decision=decision, dispatch=remaining if decision == "accepted" else None)
