#!/usr/bin/env python3
"""Does a request get its own answer when it decodes in a batch? Served, greedy, logprobs on (so no drafts).

Four prompts of different lengths (one past the indexer's 2,048-token budget, one past 8K) each decode 48
tokens alone, alone again (the control: two runs of one path), and then all four together. Over the tokens
two runs share before their texts part, the mean |difference| of the chosen token's logprob: a row that read
a neighbour's cache or a wrong position would give another text from the first token.
Then a follow-up turn on one conversation while three other streams decode: its cached tokens.
  python check.py --tokenizer <model dir> --out check.json"""
import argparse, json, os, sys, threading, time, urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../../scripts/bench"))
from decode_ab import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=23334)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--lengths", default="300,1500,3500,9000")
ap.add_argument("--out", required=True)
a = ap.parse_args()
URL = f"http://127.0.0.1:{a.port}/v1/chat/completions"


def chat(messages, n=48, **extra):
    body = {"model": "qwen4", "messages": messages, "max_tokens": n, "temperature": 0, "logprobs": True,
            "top_logprobs": 1, "chat_template_kwargs": {"enable_thinking": False}, **extra}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    c = d["choices"][0]
    return {"text": c["message"]["content"], "lp": [(t["token"], t["logprob"]) for t in c["logprobs"]["content"]],
            "usage": d["usage"]}


def together(jobs):
    out = [None] * len(jobs)

    def go(i):
        out[i] = jobs[i]()
    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out


def compare(x, y):
    n = 0
    while n < min(len(x["lp"]), len(y["lp"])) and x["lp"][n][0] == y["lp"][n][0]:
        n += 1
    gap = sum(abs(x["lp"][i][1] - y["lp"][i][1]) for i in range(n)) / max(n, 1)
    return n, round(gap, 4)


prompts = [[{"role": "user", "content": build_prompt(n, a.tokenizer, seed=500 + n) + "\n\nContinue this text for a paragraph."}]
           for n in [int(x) for x in a.lengths.split(",")]]
solo1 = [chat(p) for p in prompts]
solo2 = [chat(p) for p in prompts]
batch = together([lambda p=p: chat(p) for p in prompts])
rows = []
for i, p in enumerate(prompts):
    c, b = compare(solo1[i], solo2[i]), compare(solo1[i], batch[i])
    rows.append({"prompt_tokens": solo1[i]["usage"]["prompt_tokens"], "solo_vs_solo": c, "solo_vs_batched": b})
    print(f"{rows[-1]['prompt_tokens']:>6} prompt tokens: solo vs solo {c[0]} shared tokens, |dlogprob| {c[1]}; "
          f"solo vs batched {b[0]} shared, {b[1]}", flush=True)

# A follow-up turn while three other streams decode.
conv = prompts[2] + [{"role": "assistant", "content": solo1[2]["text"]}, {"role": "user", "content": "Now give it a one-line title."}]
t0 = time.time()
res = together([lambda: chat(conv, n=32)] + [lambda p=p: chat(p, n=200, ignore_eos=True) for p in (prompts[0], prompts[1], prompts[0])])
cached = (res[0]["usage"].get("prompt_tokens_details") or {}).get("cached_tokens")
print(f"follow-up beside three streams: {res[0]['usage']['prompt_tokens']} prompt tokens, {cached} cached, {time.time() - t0:.1f} s; "
      f"title: {res[0]['text'][:80]!r}")
json.dump({"rows": rows, "followup": {"prompt_tokens": res[0]["usage"]["prompt_tokens"], "cached": cached}}, open(a.out, "w"), indent=1)
