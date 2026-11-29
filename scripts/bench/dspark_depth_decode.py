#!/usr/bin/env python3
"""Decode tok/s of a running inkling2 server at increasing context depth (spec 13).

The context is real repo text (patch notes, docs, code) up to the target token
count, followed by a question; 256 greedy tokens with ignore_eos. Decode time
excludes the first token. Run once per server arm (plain, DSpark).

  python scripts/bench/dspark_depth_decode.py --tag dspark --depths 32768,65536,131072 --out out.json
"""
import argparse
import glob
import json
import os
import time
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def corpus() -> str:
    files = sorted(glob.glob(os.path.join(REPO, "patches", "*.md"))) + sorted(glob.glob(os.path.join(REPO, "docs", "*.md")))
    files += sorted(glob.glob(os.path.join(REPO, "scripts", "eval", "*.py")))
    return "\n\n".join(open(f, errors="ignore").read() for f in files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--depths", default="32768,65536,131072")
    ap.add_argument("--tokens", type=int, default=256)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    text = corpus()
    base = f"http://127.0.0.1:{a.port}"
    rows = []
    for depth in [int(d) for d in a.depths.split(",")]:
        # ~2.9 characters per token for this corpus; the server reports the real count.
        context = text[: int(depth * 2.9)]
        while len(context) < depth * 2.9:
            context += "\n\n" + text
        context = context[: int(depth * 2.9)]
        prompt = context + "\n\nWrite a Python function that parses the patch table above into a list of dicts."
        body = {"model": "inkling2", "messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_tokens": a.tokens, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
                "reasoning_effort": "low"}
        t0 = time.time(); first = None; usage = None
        req = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=7200) as r:
            for line in r:
                if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                    continue
                d = json.loads(line[6:])
                ch = (d.get("choices") or [{}])[0].get("delta") or {}
                if first is None and (ch.get("content") or ch.get("reasoning_content")):
                    first = time.time()
                if d.get("usage"):
                    usage = d["usage"]
        end = time.time()
        n = usage["completion_tokens"]
        rows.append({"label": depth, "prompt_tokens": usage["prompt_tokens"], "completion_tokens": n,
                     "ttft_s": round(first - t0, 1), "decode_tok_s": round((n - 1) / (end - first), 2)})
        print(a.tag, rows[-1], flush=True)
    json.dump({"tag": a.tag, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
