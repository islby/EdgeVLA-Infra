"""Experimental online planner using the existing Spark control worker and policy service."""
from unittest.mock import patch
import torch
from edgevla_client import main
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent
from edgevla_client.config.runtime_config import read_spark_config

agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
server_class = main.ZmqPolicyServer


def plan(state):
    goal, bowl, stove = (state[k] for k in ("goal", "bowl", "stove"))
    prompt = (f"用户目标：{goal}\n可用技能 STORE = 打开上层并将碗放入。STOVE = 打开炉灶。"
              f"\n当前状态：碗在上层抽屉内：{'是' if bowl else '否'}。炉灶已打开：{'是' if stove else '否'}。"
              "\n只输出仍需执行的技能代码，按用户要求的先后顺序，以逗号隔开；全部完成则只输出 DONE。")
    return agent.answer_text(prompt)[0]


def make_server(**kwargs):
    torch.manual_seed(0)
    return server_class(**kwargs, supervise=plan)


with patch.object(main, "ZmqPolicyServer", make_server):
    main.run_server(read_spark_config())
