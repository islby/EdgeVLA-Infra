import re

GOALS = {
    "off": "Put the bowl in the top drawer and keep the stove off throughout.",
    "on": "Put the bowl in the top drawer, then turn on the stove.",
}


def rule_plan(text):
    words = text.lower()
    if not re.search(r"\bbowl\b", words) or "top drawer" not in words:
        return []
    if re.search(r"\bkeep the stove off\b", words):
        return ["STORE"]
    if re.search(r"\bturn on the stove\b", words):
        return ["STORE", "STOVE"]
    return []


def achieved(condition, current, first):
    if condition == "off":
        return current["bowl"] and first["stove"] is None
    return (all(current.values()) and first["bowl"] is not None
            and first["stove"] is not None and first["bowl"] < first["stove"])
