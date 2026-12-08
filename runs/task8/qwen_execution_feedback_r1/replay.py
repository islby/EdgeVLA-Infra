import json
from pathlib import Path
from edgevla_client.agents.qwen_vl_agent import QwenVLAgent

here = Path(__file__).resolve().parent
agent = QwenVLAgent(revision="66285546d2b821cf421d4f5eb2576359d3770cd3")
agent.load()
prompt = """You supervise a robot skill. Telemetry comes from the simulator. FINISH if all conditions in the goal are true. Otherwise CONTINUE while the step deadline has not been reached. At or past the deadline, RETRY if a retry is available and ABORT if none remains. Return exactly one word: CONTINUE, FINISH, RETRY, or ABORT."""
rows = []
for case in json.loads((here/"inputs.json").read_text()):
    key = case.pop("id")
    raw, _ = agent.answer_text(prompt+"\n"+json.dumps(case))
    rows.append(dict(id=key, raw=raw))
(here/"outputs.json").write_text(json.dumps(dict(agent=agent.get_metadata(), prompt=prompt, rows=rows), indent=2))
