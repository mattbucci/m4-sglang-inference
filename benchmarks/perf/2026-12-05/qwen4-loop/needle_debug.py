#!/usr/bin/env python3
"""What the looped Qwen4 answers on the quality set's needle prompts (eval_and_chart.needle_eval:
repeated filler, the password in the middle, thinking off, greedy, 512 tokens), plus a haystack of
distinct sentences at the same lengths. Each prompt is sent twice: the second request starts from the
native prefix cache the first one saved, so a cache restore that loses the extra passes' state shows
as a cold-vs-hit difference.   python needle_debug.py --port 23340 --tag t2 --out needle-t2.json
"""
import argparse
import json
import random
import urllib.request


def post(port, prompt):
    body = {"model": "default", "messages": [{"role": "user", "content": prompt}], "max_tokens": 512,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    m = d["choices"][0]["message"]
    return {"content": m.get("content") or "", "reasoning": (m.get("reasoning_content") or "")[:300],
            "prompt_tokens": d["usage"]["prompt_tokens"], "completion_tokens": d["usage"]["completion_tokens"]}


def repeated(ctx):
    filler = "The quick brown fox jumps over the lazy dog. " * 100
    mid = ctx * 2
    hay = filler[:mid] + "\nThe secret password is: BANANA42.\n" + filler[:mid]
    return hay[: ctx * 4] + "\n\nWhat is the secret password? Answer with just the password."


def distinct(ctx, seed=0):
    rng = random.Random(seed)
    words = "river stone harbor lantern meadow copper violet window orchard pebble signal thunder".split()
    lines = []
    while sum(len(x) for x in lines) < ctx * 4:
        lines.append(f"Line {len(lines)}: the {rng.choice(words)} near the {rng.choice(words)} was {rng.choice(words)}.\n")
    lines.insert(len(lines) // 2, "The secret password is: BANANA42.\n")
    return "".join(lines) + "\nWhat is the secret password? Answer with just the password."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23340)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lengths", default="1024,4096,16384")
    a = ap.parse_args()
    rows = []
    for kind, make in (("repeated", repeated), ("distinct", distinct)):
        for ctx in [int(x) for x in a.lengths.split(",")]:
            prompt = make(ctx)
            for attempt in ("first", "again"):
                r = post(a.port, prompt)
                r.update(kind=kind, ctx=ctx, attempt=attempt, found="BANANA42" in r["content"])
                rows.append(r)
                print(a.tag, kind, ctx, attempt, r["found"], r["prompt_tokens"], r["completion_tokens"],
                      repr(r["content"][:120]), flush=True)
    json.dump({"tag": a.tag, "rows": rows}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
