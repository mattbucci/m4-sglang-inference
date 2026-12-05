#!/usr/bin/env python3
"""Would Qwen4's MTP head pay as a draft? Raw MLX, no server (patch 081's go/no-go).

  1. The target generates greedily from a prose and a code prompt; its four-stream
     hidden state before the final mixer is captured at every position.
  2. Teacher-forced acceptance: the head, fed (token i + 1, streams at i) for every
     position, predicts token i + 2; and the accepted length of a chain of K drafts
     from sampled positions (its cache trimmed back to each start).
  3. What drafting costs: the target's forward of 1..8 rows at two depths, and one
     head step.

  python scripts/bench/qwen4_mtp_probe.py --out <json>     (sglang-100-qwen4 env)
"""
import argparse
import glob
import json
import os
import statistics
import time

import mlx.core as mx

from sglang.srt.hardware_backend.mlx.qwen4_mtp_draft import load_qwen4_mtp

PROMPTS = {
    "prose": "Explain in detail how a household refrigerator keeps food cold, covering the refrigeration cycle, the role of each component and common failure modes.",
    "code": "Write a Python module that reads a CSV file, infers each column's type, and computes per-column statistics (count, mean, min, max, distinct values). Include docstrings and a small command-line interface.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--draft", default=os.path.expanduser("~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp"))
    ap.add_argument("--gen", type=int, default=256)
    ap.add_argument("--chain", type=int, default=4)
    ap.add_argument("--bits", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from mlx_lm.utils import load_model
    from transformers import AutoTokenizer

    snap = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--{a.model.replace('/', '--')}/snapshots/*/"))[0]
    from pathlib import Path

    model, _ = load_model(Path(snap))
    tok = AutoTokenizer.from_pretrained(snap)
    mixer = model.model.hyper_connection_mixer
    taps = []
    base_cls = type(mixer)

    class _Tap(base_cls):
        def __call__(self, hyper):
            taps.append(hyper)
            return super().__call__(hyper)

    mixer.__class__ = _Tap
    draft = load_qwen4_mtp(a.draft, model, quantize_bits=a.bits)
    res = {"model": a.model, "bits": a.bits, "gen": a.gen, "chain": a.chain, "prompts": {}}

    for name, text in PROMPTS.items():
        rendered = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(rendered, add_special_tokens=False)
        P = len(ids)
        cache = model.make_cache()
        taps.clear()
        logits = model(mx.array([ids]), cache=cache)
        nxt = int(mx.argmax(logits[0, -1]).item())
        tokens = ids + [nxt]
        for _ in range(a.gen - 1):
            logits = model(mx.array([[tokens[-1]]]), cache=cache)
            tokens.append(int(mx.argmax(logits[0, -1]).item()))
        hc = mx.concatenate(taps, axis=1)  # [1, L - 1, hc * d]: streams at positions 0..L-2
        L = len(tokens)
        # Teacher-forced: (token i + 1, streams at i) for i = 0 .. L - 3 predicts token i + 2.
        dcache = draft.make_cache()
        emb = draft._input_embed(mx.array([tokens[1 : L - 1]]))
        outs = []
        for lo in range(0, L - 2, 1024):
            outs.append(draft._forward_hidden(emb[:, lo : lo + 1024], hc[:, lo : min(lo + 1024, L - 2)], dcache))
        out = mx.concatenate(outs, axis=1)
        preds = mx.argmax(draft._lm_head_fn(out)[0], axis=-1).tolist()
        gen_idx = [i for i in range(L - 2) if i + 2 >= P]
        acc1 = sum(preds[i] == tokens[i + 2] for i in gen_idx) / len(gen_idx)
        # Chains of K drafts from sampled starts, newest first so trims only shorten.
        lengths = []
        fed = L - 2
        for i in sorted(gen_idx[:-a.chain:3], reverse=True):
            keep = i + 1
            for entry in dcache:
                entry.trim(fed - keep)
            fed = keep
            h = out[:, i : i + 1]
            d = [preds[i]]
            for _ in range(a.chain - 1):
                h = draft._forward_hidden(draft._input_embed(mx.array([[d[-1]]])), h, dcache)
                d.append(int(mx.argmax(draft._lm_head_fn(h)[0, -1]).item()))
            for entry in dcache:
                entry.trim(a.chain - 1)
            n = 0
            for j, t in enumerate(d):
                if i + 2 + j < L and tokens[i + 2 + j] == t:
                    n += 1
                else:
                    break
            lengths.append(n)
        dist = [sum(1 for n in lengths if n >= k) / len(lengths) for k in range(1, a.chain + 1)]
        res["prompts"][name] = {
            "prompt_tokens": P, "generated": L - P, "acc1_teacher_forced": round(acc1, 3),
            "chain_starts": len(lengths), "mean_accepted": round(statistics.mean(lengths), 3),
            "p_accept_at_least": [round(x, 3) for x in dist],
            "text": tok.decode(tokens[P:])[:300],
        }
        print(name, json.dumps({k: v for k, v in res["prompts"][name].items() if k != "text"}), flush=True)

    # Costs: target forward of n rows at two depths, one head step.
    timing = {}
    for depth in (1024, 8192):
        cache = model.make_cache()
        prompt = mx.array([[(7 * i + 11) % 50000 + 1000 for i in range(depth)]])
        for lo in range(0, depth, 2048):
            mx.eval(model(prompt[:, lo : lo + 2048], cache=cache))
        row = {}
        for n in (1, 2, 3, 4, 6, 8):
            ids = mx.array([[1000 + j for j in range(n)]])
            ts = []
            for rep in range(10):
                t0 = time.perf_counter()
                mx.eval(model(ids, cache=cache))
                ts.append(time.perf_counter() - t0)
            row[n] = round(statistics.median(ts[2:]) * 1000, 2)
        timing[depth] = row
        print("target forward ms by rows at depth", depth, row, flush=True)
    dcache = draft.make_cache()
    h = mx.zeros((1, 1, model.args.text.hc_count * model.args.text.hidden_size), dtype=mx.bfloat16)
    ts = []
    for rep in range(20):
        t0 = time.perf_counter()
        hh = draft._forward_hidden(draft._input_embed(mx.array([[1000]])), h, dcache)
        mx.eval(mx.argmax(draft._lm_head_fn(hh)[0, -1]))
        ts.append(time.perf_counter() - t0)
    timing["head_step_ms"] = round(statistics.median(ts[3:]) * 1000, 2)
    print("head step ms", timing["head_step_ms"])
    res["timing_ms"] = timing
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
