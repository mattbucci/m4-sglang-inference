#!/usr/bin/env python3
"""A request decoding in a batch reads its own context: four requests each copy their own paragraph back.

Each prompt opens with a different paragraph of docs/long-context.md between <p> tags, then filler of a
different length (so the rows sit at different depths, two of them past the indexer's 2,048-token budget), and
asks for the paragraph back. Greedy, thinking off. Alone and then all four together (twice: with logprobs, which
decode without drafts, and without). A row that read a neighbour's cache or a wrong position could not copy.
Reported: characters of the paragraph reproduced before the first difference.
  python copy_check.py --tokenizer <model dir> --out copy.json"""
import argparse, json, os, re, sys, threading, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "../../../../scripts/bench"))
from decode_ab import build_prompt

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=23334)
ap.add_argument("--tokenizer", required=True)
ap.add_argument("--filler", default="0,1200,3000,8000")
ap.add_argument("--out", required=True)
a = ap.parse_args()
doc = open(os.path.join(HERE, "../../../../docs/long-context.md")).read()
paras = [re.sub(r"\s+", " ", p).strip() for p in doc.split("\n\n")]
paras = [p[: p.rfind(" ", 0, 420)] for p in paras if len(p) > 450 and not p.startswith(("|", "#", "```"))][:4]
fill = [int(x) for x in a.filler.split(",")]
prompts = [[{"role": "user", "content": f"<p>{p}</p>\n\n" + (build_prompt(n, a.tokenizer, seed=900 + n) if n else "")
             + "\n\nRepeat the text between <p> and </p> exactly, with nothing before or after it."}]
           for p, n in zip(paras, fill)]


def chat(messages, logprobs):
    body = {"model": "qwen4", "messages": messages, "max_tokens": 220, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    if logprobs:
        body.update(logprobs=True, top_logprobs=1)
    req = urllib.request.Request(f"http://127.0.0.1:{a.port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=1800))
    return d["choices"][0]["message"]["content"].strip(), d["usage"]["prompt_tokens"]


def together(logprobs):
    out = [None] * len(prompts)

    def go(i):
        out[i] = chat(prompts[i], logprobs)
    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(prompts))]
    [t.start() for t in ts]
    [t.join() for t in ts]
    return out


def copied(text, para):
    text = text.removeprefix("<p>").strip()
    n = 0
    while n < min(len(text), len(para)) and text[n] == para[n]:
        n += 1
    return n


arms = {"alone": [chat(p, True) for p in prompts], "together, logprobs": together(True), "together": together(False),
        "together again": together(False)}
res = {}
for name, outs in arms.items():
    res[name] = [{"prompt_tokens": u, "copied": copied(t, p), "of": len(p), "text": t} for (t, u), p in zip(outs, paras)]
    print(f"{name:20s} " + "  ".join(f"{r['prompt_tokens']} tok: {r['copied']}/{r['of']}" for r in res[name]), flush=True)
json.dump(res, open(a.out, "w"), indent=1)
