#!/usr/bin/env python3
"""Fill a server's auxiliary-state (radix snapshot) slots and sample wired memory.

Each finished request leaves its windowed / recurrent state in the radix tree
(a chunk-boundary snapshot and an end state), and the slots fill lazily, so a
short stream benchmark never reaches the steady state the pool sizer has to
plan for (issue #51). This sends N distinct prompts (no shared prefix beyond
the chat template) at a fixed concurrency; with --turns each prompt opens a
conversation and the conversations take turns, so the tree keeps a prefix per
conversation alive. It samples wired memory and
kern.memorystatus_level after every completion and every --sample seconds.

  python scripts/bench/aux_slot_fill.py --port 23334 --prompts 32 --concurrency 4 \
      --prompt-tokens 6000 --out benchmarks/perf/<date>/<name>.json

Run the OOM guard alongside (CLAUDE.md). Wired pages are the number to judge
by: memorystatus_level reads high once MLX idles.
"""
import argparse
import json
import random
import subprocess
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

WORDS = (
    "river stone lantern copper meadow orbit violet harbor ember canyon quartz "
    "willow signal marble thunder falcon cedar prism glacier saffron beacon "
    "tundra velvet anchor comet juniper basalt mosaic aurora cobalt"
).split()


def wired_gb():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(out.split("page size of ")[1].split(" ")[0])
    for line in out.splitlines():
        if line.startswith("Pages wired down"):
            return int(line.split(":")[1].strip().rstrip(".")) * page / 1e9
    return float("nan")


def memorystatus_level():
    out = subprocess.run(
        ["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True
    ).stdout.strip()
    return int(out) if out.isdigit() else -1


def prompt(i, tokens, seed):
    rng = random.Random(seed * 100_003 + i)
    # ~1.3 tokens per word; a distinct opening line keeps prefixes apart.
    body = " ".join(rng.choice(WORDS) for _ in range(int(tokens / 1.3)))
    return f"Document {i} ({rng.random():.6f}).\n{body}\n\nSummarise document {i} in one sentence."


def served_model(port):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=30) as r:
        return json.load(r)["data"][0]["id"]


def send(port, model, messages, max_tokens):
    body = json.dumps(
        {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0,
        }
    ).encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=body,
        headers={"Content-Type": "application/json"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.load(r)
    return time.time() - t0, out.get("usage", {}), out["choices"][0]["message"].get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=23334)
    ap.add_argument("--prompts", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--prompt-tokens", type=int, default=6000)
    ap.add_argument("--max-tokens", type=int, default=32)
    ap.add_argument("--turns", type=int, default=1,
                    help="each prompt opens a conversation; conversations take turns for this many rounds")
    ap.add_argument("--sample", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--out")
    a = ap.parse_args()

    model = served_model(a.port)
    samples, done = [], []
    lock = threading.Lock()
    stop = threading.Event()
    t_start = time.time()

    def sample(tag):
        row = {"t": round(time.time() - t_start, 1), "wired_gb": round(wired_gb(), 2),
               "level": memorystatus_level(), "done": len(done), "tag": tag}
        with lock:
            samples.append(row)
        return row

    def sampler():
        while not stop.wait(a.sample):
            sample("tick")

    sample("start")
    threading.Thread(target=sampler, daemon=True).start()

    history = [[{"role": "user", "content": prompt(i, a.prompt_tokens, a.seed)}] for i in range(a.prompts)]
    total = a.prompts * a.turns

    def one(i):
        sec, usage, text = send(a.port, model, history[i], a.max_tokens)
        turn = (len(history[i]) + 1) // 2
        history[i].append({"role": "assistant", "content": text})
        history[i].append({"role": "user", "content": f"Name one more word from document {i}."})
        with lock:
            done.append({"i": i, "turn": turn, "seconds": round(sec, 1),
                         "prompt_tokens": usage.get("prompt_tokens")})
        row = sample(f"done {i}.{turn}")
        print(f"[{len(done)}/{total}] prompt {i} turn {turn}: {sec:.1f}s, "
              f"{usage.get('prompt_tokens')} tokens, wired {row['wired_gb']} GB, "
              f"level {row['level']}", flush=True)

    with ThreadPoolExecutor(a.concurrency) as pool:
        for _ in range(a.turns):
            list(pool.map(one, range(a.prompts)))
    time.sleep(a.sample)
    stop.set()
    sample("end")
    peak = max(samples, key=lambda r: r["wired_gb"])
    result = {
        "what": "auxiliary-state slot fill: distinct prompts, wired memory sampled",
        "label": a.label,
        "model": model,
        "prompts": a.prompts,
        "turns": a.turns,
        "concurrency": a.concurrency,
        "prompt_tokens_target": a.prompt_tokens,
        "max_tokens": a.max_tokens,
        "peak_wired_gb": peak["wired_gb"],
        "peak_at_done": peak["done"],
        "min_level": min(r["level"] for r in samples),
        "wired_after_each_quarter": {
            f"{q}/4": max((r["wired_gb"] for r in samples
                           if r["done"] <= total * q // 4), default=None)
            for q in (1, 2, 3, 4)
        },
        "requests": done,
        "samples": samples,
    }
    print(json.dumps({k: v for k, v in result.items() if k not in ("requests", "samples")}, indent=1))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(result, fh, indent=1)


if __name__ == "__main__":
    main()
