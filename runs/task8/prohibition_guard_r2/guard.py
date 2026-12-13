"""Narrow English STORE/STOVE guard, frozen before the evaluation prompts."""
import re


def guarded_plan(text, plan):
    if plan not in (["STORE"], ["STORE", "STOVE"]):
        return []
    clause = re.split(r"actually[, :]|correction[: ,]|changed my mind[^:]*:", text.lower())[-1]
    stove = r"(?:the )?(?:stove|burner)"
    start = r"(?:turn on|switch on|light|ignite|activate|start)"
    off = re.search(rf"(?:keep|leave) {stove} (?:off|alone|untouched|unlit)|"
                    rf"(?:do not|don't|never|avoid) (?:{start} {stove}|(?:turn|switch) {stove} on)|"
                    rf"(?:do not|don't|never) (?:touch|use) {stove}", clause)
    on = re.search(rf"{start} {stove}|(?:turn|switch) {stove} on", clause)
    if off:
        # Mask the prohibited action itself before checking for conflicting instructions.
        if re.search(rf"{start} {stove}|(?:turn|switch) {stove} on", clause[:off.start()] + clause[off.end():]):
            return []
        return ["STORE"]
    if on:
        return plan if plan == ["STORE", "STOVE"] else []
    return []
