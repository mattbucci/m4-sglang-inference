#!/usr/bin/env python3
"""DSpark draft acceptance on Inkling-2-Mini, outside the server (spec 13).

Runs the target greedily with mlx-lm on its own caches and, before each step,
asks the DSpark draft for its proposals after the newest token. Reports how many
leading proposals equal the target's own next greedy tokens (the accept length
a greedy verify would get, plus the bonus token) per draft position, and the
time per draft. Needs the `inkling2` env (mlx-lm with ml-explore/mlx-lm#2086).

  python scripts/eval/dspark_acceptance_probe.py --draft <dir with mtp.safetensors + config.json> \
      [--model mlx-community/Inkling-2-Mini-4bit] [--steps 48] [--prompts 3]
"""
import argparse
import time

import mlx.core as mx
from mlx_lm import load

from sglang.srt.hardware_backend.mlx.dspark_draft import DSparkContext, TapCapture, load_dspark

PROMPTS = [
    "Write a Python function that merges overlapping intervals, with a short docstring.",
    "Explain in a paragraph why the sky looks blue during the day and red at sunset.",
    "List the steps to set up a Python virtual environment and install requests.",
    "Summarize the plot of Romeo and Juliet in five sentences.",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Inkling-2-Mini-4bit")
    ap.add_argument("--draft", required=True)
    ap.add_argument("--steps", type=int, default=48, help="target tokens per prompt")
    ap.add_argument("--prompts", type=int, default=3)
    a = ap.parse_args()

    model, tok = load(a.model)
    draft = load_dspark(a.draft, model)
    capture = TapCapture(model, draft.config.target_layer_ids)
    block = draft.config.block_size - 1
    totals, draft_s, cycles = [], [], 0
    per_pos = [0] * block
    for text in PROMPTS[: a.prompts]:
        ids = tok.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                      tokenize=True)
        ids = [int(t) for t in (ids["input_ids"] if not isinstance(ids, list) else ids)]
        cache = model.make_cache()
        ctx = DSparkContext(draft)
        logits = model(mx.array([ids], dtype=mx.int32), cache=cache)
        ctx.commit(capture.taps(), 0)
        tokens = [int(mx.argmax(logits[0, -1]).item())]
        # Greedy target continuation, one token per forward; taps committed as fed.
        stream = []
        for _ in range(a.steps + block):
            stream.append(tokens[-1])
            logits = model(mx.array([[tokens[-1]]], dtype=mx.int32), cache=cache)
            tokens.append(int(mx.argmax(logits[0, -1]).item()))
        # Replay with drafts: at step i the context holds the prompt + stream[:i].
        cache = model.make_cache()
        ctx = DSparkContext(draft)
        model(mx.array([ids], dtype=mx.int32), cache=cache)
        ctx.commit(capture.taps(), 0)
        mx.eval(ctx.layers, ctx.newest_taps)
        accepted = []
        for i in range(a.steps):
            t0 = time.time()
            props = ctx.propose(tokens[i], block)
            draft_s.append(time.time() - t0)
            truth = tokens[i + 1 : i + 1 + block]
            k = 0
            while k < len(props) and props[k] == truth[k]:
                per_pos[k] += 1
                k += 1
            accepted.append(k)
            cycles += 1
            model(mx.array([[tokens[i]]], dtype=mx.int32), cache=cache)
            ctx.commit(capture.taps(), len(ids) + i)
            # Evaluate the target step and the context it adds, so the timer above sees the draft only.
            mx.eval(ctx.layers, ctx.newest_taps)
        mean = sum(accepted) / len(accepted)
        totals.extend(accepted)
        print(f"prompt {len(ids):4d} tokens: mean accepted drafts {mean:.2f} of {block}, accept length {mean + 1:.2f}",
              flush=True)
    mean = sum(totals) / len(totals)
    print(f"ALL: mean accepted drafts {mean:.2f}, accept length {mean + 1:.2f}; per-position hit rate "
          f"{[round(c / cycles, 2) for c in per_pos]}; draft {1000 * sum(draft_s) / len(draft_s):.1f} ms mean")


if __name__ == "__main__":
    main()
