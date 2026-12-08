"""Two planners for requests involving STORE and STOVE; both read the same state."""
import re


def rule(goal, bowl, stove):
    # Interpret the final correction and order the two object mentions.
    clause = re.split(r"改成|改为|不对[，,]|改一下[：:]", goal)[-1]
    bowl_word = re.search(r"碗|餐具", clause)
    stove_word = re.search(r"炉灶|炉子|灶台|开炉|点火|开火", clause)
    if not bowl_word or not stove_word:
        return "UNKNOWN"
    ordered = sorted([(bowl_word.start(), "STORE", bowl), (stove_word.start(), "STOVE", stove)])
    return ",".join(skill for _,skill,done in ordered if not done) or "DONE"


def qwen(agent, goal, bowl, stove):
    prompt = (f"用户目标：{goal}\n可用技能 STORE = 打开上层并将碗放入。STOVE = 打开炉灶。"
              f"\n当前状态：碗在上层抽屉内：{'是' if bowl else '否'}。炉灶已打开：{'是' if stove else '否'}。"
              "\n只输出仍需执行的技能代码，按用户要求的先后顺序，以逗号隔开；全部完成则只输出 DONE。")
    return agent.answer_text(prompt)[0]
