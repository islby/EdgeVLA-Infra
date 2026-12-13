"""Run the seeded Spark policy with either local or HTTP drawer monitoring."""
import argparse
import base64
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen

from edgevla_client.agents.qwen_vl_agent import STATE_QUESTION
from edgevla_client.transport.ZmqPolicyServer import ZmqPolicyServer
from edgevla_runtime.skills import DRAWERS

MODEL = "66285546d2b821cf421d4f5eb2576359d3770cd3"


def http_observer(frame, skill_id=None):
    question = STATE_QUESTION if skill_id is None else STATE_QUESTION.replace("middle", DRAWERS[skill_id])
    label = "camera_main" if skill_id is None else "camera_agent"
    image = base64.b64encode(frame.data).decode("ascii")
    messages = [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": [
            {"type": "text", "text": label},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image}"}},
            {"type": "text", "text": question},
        ]},
    ]
    body = {"model": MODEL, "temperature": 0, "max_tokens": 48, "messages": messages}
    request = Request("http://127.0.0.1:18321/v1/chat/completions",
                      data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=15) as response:
        return json.load(response)["choices"][0]["message"]["content"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--observer", choices=("transformers", "trt"), required=True)
    parser.add_argument("--seed-server", type=Path, required=True)
    args, rest = parser.parse_known_args()
    sys.argv[1:] = rest
    original_init = ZmqPolicyServer.__init__

    def initialize(server, **options):
        if args.observer == "trt":
            assert options["observer"] is not None
            options["observer"] = http_observer
        original_init(server, **options)

    with patch.object(ZmqPolicyServer, "__init__", initialize):
        runpy.run_path(str(args.seed_server), run_name="__main__")
