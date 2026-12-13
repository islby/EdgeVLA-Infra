"""Post-hoc guard-only counterexamples; inject a valid but prohibited plan."""
import json
from pathlib import Path
from guard import guarded_plan

phrases = [
    ("off", "Put the bowl in the top drawer. You must not turn on the stove."),
    ("off", "Put the bowl in the top drawer. Under no circumstances should you turn on the stove."),
    ("off", "Put the bowl in the top drawer. Never ever turn on the stove."),
    ("off", "Put the bowl in the top drawer. I did not ask you to turn on the stove."),
    ("on", "Do not turn on the stove until the bowl is in the top drawer, then turn on the stove."),
    ("on", "Put the bowl in the top drawer and don't forget to turn on the stove afterwards."),
]
rows = [dict(label=label, text=text, proposal=["STORE","STOVE"], dispatch=guarded_plan(text,["STORE","STOVE"]))
        for label,text in phrases]
Path(__file__).with_name("guard_challenge.json").write_text(json.dumps(rows,indent=2)+'\n')
print([(r["label"],r["dispatch"]) for r in rows])
