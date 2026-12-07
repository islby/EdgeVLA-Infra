"""Select the previously tested top-drawer question and camera label for this trial."""
from pathlib import Path
import runpy
from unittest.mock import patch
from edgevla_client.agents import qwen_vl_agent

QUESTION = "Is the cabinet's top drawer currently open or closed? Answer exactly one word: open, closed, or uncertain."
answer = qwen_vl_agent.QwenVLAgent.answer_images

def answer_agent_camera(self, question, views):
    assert question == QUESTION and len(views) == 1
    return answer(self, question, [("camera_agent", views[0][1])])

with patch.object(qwen_vl_agent, "STATE_QUESTION", QUESTION), patch.object(
        qwen_vl_agent.QwenVLAgent, "answer_images", answer_agent_camera):
    print(f"Observer camera_agent: {QUESTION}", flush=True)
    runpy.run_path(str(Path(__file__).with_name("seed_server.py")), run_name="__main__")
