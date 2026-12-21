#!/usr/bin/env python3
"""What one draft step of Qwen4's MTP head costs as the head's own context grows. Raw MLX.

In serving the head keeps the whole prompt (``QwenMtpContext.keeps_prompt``): its layer's attention and
sparse indexer hold a row a prompt token, so a draft step attends over the prompt as a target layer does.
This feeds the head random hidden states in 1,024-row chunks, as ``feed_prompt`` does during prefill, and at
each depth times single draft steps (one row through the head's layer, then the guess trimmed, as
``propose_lazy`` runs them) and feeds of two to four rows (the verified rows a drafting forward hands
back, ``_feed_held``).

  python scripts/bench/qwen4_mtp_head_depth_probe.py --depths 1024,8192,32768,65536,122880 --out <json>
  (sglang-101-qwen4 env; no server may be running)
"""
import argparse
import json
import os
import statistics
import sys
import time

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_decode_census as census  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--draft", default=os.path.expanduser("~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp"))
    ap.add_argument("--depths", default="1024,8192,32768,65536,122880")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--qsa-kernels", action="store_true", help="patch the head's layer with the QSA decode kernels")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from sglang.srt.hardware_backend.mlx.qwen4_mtp_draft import _context_cls, load_qwen4_mtp

    mx.set_cache_limit(4 << 30)
    eng = census.Engine(census.resolve_model_dir(a.model))
    draft = load_qwen4_mtp(a.draft, eng.lm, quantize_bits=8)
    if a.qsa_kernels:
        from sglang.srt.hardware_backend.mlx.qwen4_qsa_kernels import patch_qwen4_qsa

        print("QSA kernels on the head:", patch_qwen4_qsa(draft.head), flush=True)
    ctx = _context_cls()(draft)
    width = draft.head.hc * draft.head.d
    mx.random.seed(0)
    res = {"qsa_kernels": a.qsa_kernels, "depths": []}
    fed = 0
    for depth in [int(d) for d in a.depths.split(",")]:
        t0 = time.perf_counter()
        while fed < depth:
            n = min(1024, depth - fed)
            hidden = (mx.random.normal((1, n, width)) * 0.5).astype(mx.bfloat16)
            ctx.commit(hidden, fed)
            ctx._feed_held(mx.random.randint(0, 1000, (n,)).tolist())
            fed += n
        feed_s = time.perf_counter() - t0
        last = ctx.last_hidden
        embed = draft._input_embed(mx.array([[1]], dtype=mx.int32)) * draft._input_embed_scale
        mx.eval(embed, last)

        def step():
            out = draft._forward_hidden(embed, last, ctx.cache)
            mx.eval(out)
            for entry in ctx.cache:
                entry.trim(1)

        for _ in range(8):
            step()
        ms = []
        for _ in range(a.steps):
            t = time.perf_counter()
            step()
            ms.append((time.perf_counter() - t) * 1e3)
        kv, idx = ctx.cache[0].caches
        print(f"  head caches: attention keys {kv.keys.dtype} {tuple(kv.keys.shape)} offset {kv.offset}; "
              f"indexer keys {idx.keys.dtype} {tuple(idx.keys.shape)}", flush=True)
        row = {"depth": depth, "step_ms": round(statistics.median(ms), 3), "feed_s": round(feed_s, 1), "feed_ms": {}}
        for rows in (2, 3, 4):
            hid = (mx.random.normal((1, rows, width)) * 0.5).astype(mx.bfloat16)
            emb = draft._input_embed(mx.array([[1] * rows], dtype=mx.int32)) * draft._input_embed_scale
            mx.eval(hid, emb)

            def feed():
                out = draft._forward_hidden(emb, hid, ctx.cache)
                mx.eval(out)
                for entry in ctx.cache:
                    entry.trim(rows)

            for _ in range(4):
                feed()
            ms = []
            for _ in range(a.steps // 2):
                t = time.perf_counter()
                feed()
                ms.append((time.perf_counter() - t) * 1e3)
            row["feed_ms"][rows] = round(statistics.median(ms), 3)
        res["depths"].append(row)
        print(f"head context {depth:>7}: {row['step_ms']:.2f} ms a draft step; feeds of 2 / 3 / 4 rows "
              + " / ".join(f"{row['feed_ms'][r]:.2f}" for r in (2, 3, 4)) + f" ms (fed in {feed_s:.1f} s)", flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
