"""Loopback-only, single-request control for the Task 10 image replay."""
import argparse
import base64
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from edgevla_client.agents.qwen_vl_agent import QwenVLAgent
from edgevla_client.agents.skill_planner import decode_rgb
from edgevla_client.transport.observation_pb2 import ImageFrame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    args = parser.parse_args()
    reference = json.loads(Path(__file__).with_name("transformers.json").read_text())
    agent = QwenVLAgent(revision=reference["model"]["revision"])
    agent.load()
    assert agent.get_metadata() == reference["model"]

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", 0))
            if not 0 < length <= 2_000_000:
                self.send_error(400)
                return
            payload = json.loads(self.rfile.read(length))
            system, user = payload["messages"]
            label, image, question = user["content"]
            assert payload["model"] == agent.checkpoint
            assert system == dict(role="system", content="You are a helpful assistant.")
            assert payload["temperature"] == 0 and payload["max_tokens"] == 48
            uri = image["image_url"]["url"]
            prefix = "data:image/jpeg;base64,"
            assert uri.startswith(prefix)
            jpeg = base64.b64decode(uri[len(prefix):], validate=True)
            frame = ImageFrame(camera_name=label["text"], width=768, height=768,
                               encoding="jpeg", data=jpeg)
            raw, prompt = agent.answer_images(question["text"], [(label["text"], decode_rgb(frame))])
            assert prompt == reference["prompt"]
            data = json.dumps({"choices": [{"message": {"content": raw}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    with HTTPServer(("127.0.0.1", args.port), Handler) as server:
        print("READY", flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
