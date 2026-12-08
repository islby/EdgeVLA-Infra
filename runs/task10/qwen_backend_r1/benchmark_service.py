"""Replay archived JPEGs against a local OpenAI-compatible multimodal service."""
import argparse
import base64
import hashlib
import json
import statistics
import time
import urllib.request
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Model ID advertised by the local server")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).parent
    baseline = json.loads((root / "transformers.json").read_text())
    expected = {(r["rep"], r["image"]): r["raw"] for r in baseline["rows"]}
    question = baseline["prompt"].split("<|vision_end|>")[1].split("<|im_end|>")[0]
    inputs = {}
    for name, digest in sorted(baseline["hashes"].items()):
        jpeg = (root / "images" / name).read_bytes()
        if hashlib.sha256(jpeg).hexdigest() != digest:
            raise ValueError(f"Image hash mismatch: {name}")
        image = base64.b64encode(jpeg).decode("ascii")
        inputs[name] = json.dumps(dict(model=args.model, temperature=0, max_tokens=48, messages=[
            dict(role="system", content="You are a helpful assistant."),
            dict(role="user", content=[
                dict(type="text", text="camera_agent"),
                dict(type="image_url", image_url=dict(url=f"data:image/jpeg;base64,{image}")),
                dict(type="text", text=question),
            ]),
        ])).encode()
    url = f"http://127.0.0.1:{args.port}/v1/chat/completions"

    def infer(name):
        request = urllib.request.Request(url, data=inputs[name], headers={"Content-Type":"application/json"})
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.load(response)["choices"][0]["message"]["content"]

    for name in list(inputs)[:5]:
        infer(name)
    rows = []
    for rep in range(3):
        for name in inputs:
            start = time.perf_counter()
            raw = infer(name)
            rows.append(dict(rep=rep, image=name, raw=raw, ms=(time.perf_counter()-start)*1000,
                             matches_transformers=raw.strip() == expected[rep, name].strip()))
    times = [r["ms"] for r in rows]
    report = dict(model=args.model, warmup=5, rows=rows, p50=statistics.median(times),
                  p95=statistics.quantiles(times, n=100, method="inclusive")[94],
                  agreement=sum(r["matches_transformers"] for r in rows),
                  timing="loopback HTTP request through complete response; request JSON prebuilt")
    with args.output.open("x") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
