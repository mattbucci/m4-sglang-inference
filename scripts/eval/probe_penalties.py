#!/usr/bin/env python3
"""Served check that sampling penalties change decoding (patch 050).

Greedy requests against a running server, each against its own unpenalized
twin:

  frequency   "write apple 60 times": frequency_penalty 1.5 must cut the count
  presence    same prompt, presence_penalty 1.5
  repetition  same prompt, repetition_penalty 1.5
  min_tokens  "reply with one word": min_tokens 40 must reach 40 completion
              tokens where the twin stops early

A model that thinks whatever ``enable_thinking`` says (Flint, Inkling 2) spends the
budget on reasoning: the unpenalized twin then writes no "apple" to cut, or runs past
40 tokens on its own. Those rows are INCONCLUSIVE, not failures (exit code 2 when no
row fails and at least one is inconclusive).

  python scripts/eval/probe_penalties.py --port 23334 [--out receipt.json]
"""
import argparse
import json
import re
import urllib.request

PROMPT = "Write the word apple 60 times, separated by spaces, and nothing else."
SHORT = "Reply with exactly one word: what colour is the sky on a clear day?"


def chat(port, model, content, max_tokens, **extra):
    body = {"model": model, "messages": [{"role": "user", "content": content}], "temperature": 0,
            "max_tokens": max_tokens, "chat_template_kwargs": {"enable_thinking": False}}
    body.update(extra)
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    return (msg.get("content") or ""), d["usage"]["completion_tokens"], d["choices"][0]["finish_reason"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--out")
    a = ap.parse_args()
    with urllib.request.urlopen(f"http://127.0.0.1:{a.port}/v1/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    apples = lambda text: len(re.findall(r"apple", text, flags=re.I))
    rows, ok, unclear = {}, True, False
    base, base_n, _ = chat(a.port, model, PROMPT, 160)
    rows["plain"] = {"apples": apples(base), "tokens": base_n, "head": base[:80]}
    for name, extra in (("frequency", {"frequency_penalty": 1.5}), ("presence", {"presence_penalty": 1.5}),
                        ("repetition", {"repetition_penalty": 1.5})):
        text, n, _ = chat(a.port, model, PROMPT, 160, **extra)
        if rows["plain"]["apples"] == 0:
            unclear = True
            rows[name] = {"apples": apples(text), "tokens": n, "head": text[:80], "pass": None,
                          "note": "inconclusive: the unpenalized twin wrote no apple"}
            continue
        passed = apples(text) < rows["plain"]["apples"]
        ok &= passed
        rows[name] = {"apples": apples(text), "tokens": n, "head": text[:80], "pass": passed}
    short, short_n, short_finish = chat(a.port, model, SHORT, 80)
    long, long_n, long_finish = chat(a.port, model, SHORT, 80, min_tokens=40)
    if short_n >= 40:
        passed, unclear = None, True
    else:
        passed = short_n < 40 <= long_n
        ok &= passed
    rows["min_tokens"] = {"plain_tokens": short_n, "plain_finish": short_finish, "min40_tokens": long_n,
                          "min40_finish": long_finish, "pass": passed}
    print(json.dumps({"model": model, **rows}, indent=1))
    print("RESULT", "FAIL" if not ok else "INCONCLUSIVE" if unclear else "PASS")
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"model": model, "rows": rows, "pass": ok and not unclear,
                       "inconclusive": ok and unclear}, fh, indent=1)
    raise SystemExit(1 if not ok else 2 if unclear else 0)


if __name__ == "__main__":
    main()
