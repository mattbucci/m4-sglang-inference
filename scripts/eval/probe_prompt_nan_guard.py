#!/usr/bin/env python3
"""Gate for patch 068 on a running server launched with
``SGLANG_MLX_PREFILL_NAN_INJECT=1`` (the first prompt forward the server runs
is reported broken; a launch that warms up first needs 2).

The same prompt is sent four times. Exactly one of the first two runs must
fail with an error, and every run after it must answer. Whether the run after
the failure started cold is read from the server log: its line must show no
cached tokens beyond what an unrelated prompt shares, and the run after that
a cache hit.

  python scripts/eval/probe_prompt_nan_guard.py --port 23334
  grep -oE "#new-token: [0-9]+, #cached-token: [0-9]+" <server log>
"""
import argparse
import json
import random
import sys
import urllib.error
import urllib.request

WORDS = "river stone lantern copper meadow orbit violet harbor ember canyon quartz willow".split()


def prompt(seed, n=700):
    rng = random.Random(seed)
    return f"Document {seed}: " + " ".join(rng.choice(WORDS) for _ in range(n)) + "\n\nReply with the single word: ready"


def chat(port, model, text):
    body = json.dumps({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 16,
                       "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body, {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        return {"status": e.code, "error": e.read().decode()[:200]}
    if "choices" not in d:
        return {"status": 500, "error": json.dumps(d)[:200]}
    choice = d["choices"][0]
    details = d["usage"].get("prompt_tokens_details") or {}
    return {"status": 200, "finish": choice.get("finish_reason"), "text": choice["message"].get("content") or "",
            "prompt": d["usage"]["prompt_tokens"], "cached": details.get("cached_tokens") or 0,
            "error": json.dumps(choice.get("matched_stop") or d.get("error") or "")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    a = ap.parse_args()
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    fails = []

    def check(name, ok, detail):
        print(("PASS " if ok else "FAIL ") + name, detail)
        if not ok:
            fails.append(name)

    runs = [chat(a.port, model, prompt(2)) for _ in range(4)]
    for i, run in enumerate(runs):
        print(f"run {i + 1}:", run)
    failed = [i for i, run in enumerate(runs) if run["status"] != 200 or run.get("finish") == "abort"]
    check("exactly one of the first two runs fails (the injected prompt)",
          len(failed) == 1 and failed[0] < 2, failed)
    check("every later run of the same prompt answers",
          bool(failed) and all(run["status"] == 200 for run in runs[failed[0] + 1:]), failed)
    print("PROMPT NAN GUARD " + ("PASS" if not fails else "FAIL: " + ", ".join(fails)))
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
