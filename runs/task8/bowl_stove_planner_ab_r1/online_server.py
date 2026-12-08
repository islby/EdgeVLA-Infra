import os
from planners import rule, qwen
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
    if os.environ["PLANNER"] == "rule":
        return rule(goal, bowl, stove)
    return qwen(agent, goal, bowl, stove)



def make_server(**kwargs):
    torch.manual_seed(0)
    return server_class(**kwargs, supervise=plan)


with patch.object(main, "ZmqPolicyServer", make_server):
    main.run_server(read_spark_config())
