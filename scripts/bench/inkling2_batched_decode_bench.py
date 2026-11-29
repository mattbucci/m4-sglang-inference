#!/usr/bin/env python3
"""Aggregate decode of Inkling-2-Mini with B requests in one forward (issue #43).

Each request prefills its own native cache list (distinct prompts of
--context tokens, 2048-token chunks), the lists join a NativeBatch, and the
batch decodes --steps greedy tokens per row. Reports ms per step and aggregate
tok/s per batch size, the model ceiling a served batched path can reach, and
checks each row's greedy tokens against the same request decoded alone
(--check; one-row vs several-row rounding may flip a late token, so this
reports the first divergent step instead of failing).

  python scripts/bench/inkling2_batched_decode_bench.py --batches 1 2 4 8 \
      --context 1024 --steps 64 --kernels --out <json>

--kernels installs patch 047's expert kernel and verify attention as the
server does; with them a several-request decode row takes patch 057's batched
kernel on global visits, and mlx-lm's reference attention on sliding ones
(rotated keys, at most 1024). Without them every visit takes the reference
path. Needs the inkling env and a quiet GPU; run the OOM guard.
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "components", "sglang", "python"))

import mlx.core as mx  # noqa: E402
from mlx_lm import load  # noqa: E402

from sglang.srt.hardware_backend.mlx.inkling2_batch import NativeBatch  # noqa: E402


def prefill(model, prompt, chunk):
    cache = model.make_cache()
    out = None
    for i in range(0, len(prompt), chunk):
        out = model(mx.array([prompt[i : i + chunk]], dtype=mx.int32), cache=cache)
        mx.eval(out)
    return cache, int(mx.argmax(out[0, -1]))


def prompt_tokens(i, n, vocab):
    # Deterministic and distinct per request; no shared prefix.
    return [(7919 * (i + 1) * (k + 3) + 104729 * i) % vocab for k in range(n)]


def run_batch(model, b, context, steps, chunk, vocab):
    batch = NativeBatch()
    nxt = {}
    for i in range(b):
        cache, tok = prefill(model, prompt_tokens(i, context, vocab), chunk)
        batch.join(req_id=str(i), cache=cache)
        nxt[str(i)] = tok
    streams = {rid: [tok] for rid, tok in nxt.items()}
    # Two warm-up steps compile the shapes.
    times = []
    for step in range(steps + 2):
        t0 = time.perf_counter()
        out = batch.step(model, nxt)
        picks = {rid: mx.argmax(row) for rid, row in out.items()}
        mx.eval(list(picks.values()))
        dt = time.perf_counter() - t0
        if step >= 2:
            times.append(dt)
        for rid, p in picks.items():
            nxt[rid] = int(p)
            streams[rid].append(nxt[rid])
    del batch
    mx.clear_cache()
    ms = 1000 * sum(times) / len(times)
    return {"ms_per_step": round(ms, 2), "aggregate_tok_s": round(1000 * b / ms, 2)}, streams


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Inkling-2-Mini-4bit")
    ap.add_argument("--batches", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--context", type=int, default=1024)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=2048)
    ap.add_argument("--kernels", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()

    model, tok = load(a.model)
    if a.kernels:
        from sglang.srt.hardware_backend.mlx.inkling2_verify_attention import patch_inkling2_attention
        from sglang.srt.hardware_backend.mlx.moe.inkling2_verify_experts import patch_inkling2_experts

        print("expert kernel blocks:", patch_inkling2_experts(model),
              "verify attention layers:", patch_inkling2_attention(model))
    vocab = min(tok.vocab_size, 190000)
    result = {"model": a.model, "context": a.context, "steps": a.steps, "kernels": a.kernels, "by_batch": {}}
    solo_streams = {}
    for b in a.batches:
        row, streams = run_batch(model, b, a.context, a.steps, a.chunk, vocab)
        if b == 1:
            solo_streams["0"] = streams["0"]
        if a.check and b > 1:
            for rid in list(streams)[: min(b, 4)]:
                if rid not in solo_streams:
                    _, s = run_batch_one(model, int(rid), a, vocab)
                    solo_streams[rid] = s
            first = {}
            for rid in solo_streams:
                if rid in streams:
                    diff = [k for k, (x, y) in enumerate(zip(streams[rid], solo_streams[rid])) if x != y]
                    first[rid] = diff[0] if diff else None
            row["first_divergent_step_vs_solo"] = first
        row["peak_memory_gb"] = round(mx.get_peak_memory() / 1e9, 2)
        mx.reset_peak_memory()
        result["by_batch"][b] = row
        print(f"B={b}: {row}", flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(result, fh, indent=1)


def run_batch_one(model, i, a, vocab):
    """Request i decoded alone (B = 1 on its own prompt)."""
    batch = NativeBatch()
    cache, tok = prefill(model, prompt_tokens(i, a.context, vocab), a.chunk)
    batch.join(req_id=str(i), cache=cache)
    stream = [tok]
    for _ in range(a.steps + 2):
        out = batch.step(model, {str(i): stream[-1]})
        stream.append(int(mx.argmax(out[str(i)])))
    return None, stream


if __name__ == "__main__":
    main()
