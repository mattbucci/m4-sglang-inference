#!/usr/bin/env python3
"""Decode tok/s of a running server on a prose and code prompt mix (draft arms).

A drafter's speed depends on what it is asked to guess: code is accepted far
more often than prose, and sampling lowers both. Six short prompts (three
prose, three code), each decoded for --tokens tokens with ignore_eos, once
greedy and once with no sampling fields (the checkpoint's generation config,
as an agent harness sends). Reports tokens over decode time per mode and
class; decode time excludes the first token. Run once per server arm.
--mode NAME='<JSON>' adds a mode sending those sampling fields (a card's
non-thinking profile, a penalty).

  python scripts/bench/draft_mix_decode.py --tag k4 --out out.json
  python scripts/bench/draft_mix_decode.py --tag k4 --out out.json \
      --mode 'nothink={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}'
"""
import argparse
import json
import time
import urllib.request

PROMPTS = {
    "prose": [
        "Write a short essay on why cities grew up along rivers.",
        "Explain to a new sailor how tides work and why they matter in a harbour.",
        "Tell a short story about a lighthouse keeper who finds a letter in a bottle.",
    ],
    "code": [
        "Write a Python function that merges overlapping intervals, with a docstring and three tests.",
        "Write a Python class for an LRU cache with get and put in O(1), with type hints.",
        "Write a Python script that reads a CSV file and prints the mean of every numeric column.",
    ],
}


def run(base, model, prompt, tokens, greedy, fields=None):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": tokens,
            "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    if greedy:
        body["temperature"] = 0
    body.update(fields or {})
    req = urllib.request.Request(f"{base}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    first = usage = None
    with urllib.request.urlopen(req, timeout=3600) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            delta = (d.get("choices") or [{}])[0].get("delta") or {}
            if first is None and (delta.get("content") or delta.get("reasoning_content")):
                first = time.time()
            if d.get("usage"):
                usage = d["usage"]
    return usage["completion_tokens"] - 1, time.time() - first


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--tokens", type=int, default=200)
    ap.add_argument("--repeats", type=int, default=1)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", action="append", default=[], help="NAME='<JSON sampling fields>'")
    ap.add_argument("--only-modes", action="store_true", help="run the --mode modes alone")
    a = ap.parse_args()
    extra = dict((m.split("=", 1)[0], json.loads(m.split("=", 1)[1])) for m in a.mode)
    base = f"http://127.0.0.1:{a.port}"
    with urllib.request.urlopen(f"{base}/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    run(base, model, "Say hello.", 8, True)  # warm the kernels
    out = {"tag": a.tag, "model": model, "tokens": a.tokens, "repeats": a.repeats, "cells": {}}
    for mode in (() if a.only_modes else ("greedy", "defaults")) + tuple(extra):
        for kind, prompts in PROMPTS.items():
            n = t = 0.0
            for _ in range(a.repeats):
                for prompt in prompts:
                    dn, dt = run(base, model, prompt, a.tokens, mode == "greedy", extra.get(mode))
                    n, t = n + dn, t + dt
            out["cells"][f"{mode}/{kind}"] = round(n / t, 2)
            print(a.tag, mode, kind, round(n / t, 2), flush=True)
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
