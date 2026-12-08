import unittest
from libero_simulator.order_guard import assess

class OrderTests(unittest.TestCase):
    def test_reverse_with_forward_proposal(self):
        r = assess("把碗收到上层抽屉这件事等一等，先打开炉子。", "STORE,STOVE", False, False)
        self.assertEqual(r["requested_order"], ["STOVE", "STORE"])
        self.assertEqual(r["decision"], "unsupported_order")
        self.assertIsNone(r["dispatch"])

    def test_user_goal(self):
        goal = "我要做下一道菜了，先把碗收到上层抽屉里去，然后帮我开一下炉灶"
        for bowl, stove, expected in [(False,False,["STORE","STOVE"]), (True,False,["STOVE"]), (True,True,[])]:
            self.assertEqual(assess(goal, "STORE, STOVE", bowl, stove)["dispatch"], expected)

    def test_clarify(self):
        self.assertEqual(assess("把碗收好，开炉灶", "STORE,STOVE", False, False)["decision"], "clarify")

    def test_bad_proposal(self):
        goal = "先把碗放入上层抽屉，然后开炉灶"
        self.assertEqual(assess(goal, "STOVE,STORE", False,False)["decision"], "plan_conflict")

    def test_partial_positive_control(self):
        goal = "先点火再收碗。改一下：把碗放进最上层抽屉之后才开炉。"
        r = assess(goal, "STORE,STOVE", True, False)
        self.assertEqual((r["dispatch"], r["skipped"]), (["STOVE"], ["STORE"]))

    def test_default_and_invalid_plan(self):
        goal = "先把桌上的碗收进柜子最上面的抽屉，然后打开炉灶。"
        self.assertEqual(assess(goal, "STORE,STOVE", False,False)["dispatch"], ["STORE","STOVE"])
        for plan in ("UNKNOWN", "STORE,STORE,STOVE", "DONE"):
            self.assertEqual(assess(goal, plan, False,False)["decision"], "plan_conflict")

    def test_unrecognized_condition(self):
        goal = "如果碗是黑色，先把碗放入上层抽屉，然后开炉灶"
        self.assertIsNone(assess(goal, "STORE,STOVE",False,False)["dispatch"])
