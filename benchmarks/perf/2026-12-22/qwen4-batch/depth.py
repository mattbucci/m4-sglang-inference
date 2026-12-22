#!/usr/bin/env python3
"""Four requests of about 30K tokens each at once on the four-slot preset: all complete, and the peak of wired
memory while they run (sampled every 2 s).  python depth.py --tokenizer <model dir>"""
import argparse, json, os, subprocess, sys, threading, time, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../scripts/bench"))
from decode_ab import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--tokens", type=int, default=30000)
ap.add_argument("--n", type=int, default=4)
a = ap.parse_args()
peak, done = [0.0], [False]


def wired():
    while not done[0]:
        for line in subprocess.run(["vm_stat"], capture_output=True, text=True).stdout.splitlines():
            if "wired" in line:
                peak[0] = max(peak[0], int(line.split()[-1].rstrip(".")) * 16384 / 1e9)
        time.sleep(2)


def one(i, out):
    body = {"model": "qwen4", "max_tokens": 200, "temperature": 0, "ignore_eos": True,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": build_prompt(a.tokens, a.tokenizer, seed=40 + i) + "\n\nSummarise the text."}]}
    t0 = time.time()
    d = json.load(urllib.request.urlopen(urllib.request.Request(
        "http://127.0.0.1:23334/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=3600))
    out[i] = (d["usage"]["prompt_tokens"], d["usage"]["completion_tokens"], round(time.time() - t0, 1))


threading.Thread(target=wired, daemon=True).start()
out = [None] * a.n
ts = [threading.Thread(target=one, args=(i, out)) for i in range(a.n)]
t0 = time.time()
[t.start() for t in ts]
[t.join() for t in ts]
done[0] = True
print(f"{a.n} requests (prompt tokens, completion tokens, seconds): {out}; wall {time.time() - t0:.0f} s; peak wired {peak[0]:.1f} GB")
