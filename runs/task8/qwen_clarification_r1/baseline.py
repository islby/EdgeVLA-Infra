TOP = "open_top_drawer_and_put_bowl_inside"
MIDDLE = "open_middle_drawer"
def rule(goal):
    middle = any(k in goal for k in ("中间", "中层", "第二"))
    top = any(k in goal for k in ("上层", "最上", "最高"))
    if any(k in goal for k in ("关", "拿出", "取出")) or (middle and top):
        return "ABORT"
    if middle and "碗" not in goal and any(k in goal for k in ("打开", "拉")):
        return MIDDLE
    if top and "碗" in goal and any(k in goal for k in ("放进", "收", "放到")):
        return TOP
    return "ABORT"


