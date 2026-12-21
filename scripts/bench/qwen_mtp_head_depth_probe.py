#!/usr/bin/env python3
"""What one draft step of a Qwen3.5-family MTP head costs as the head's own context grows. Raw MLX.

The head (mlx-vlm ``Qwen3_5MTPDraftModel``, patch 067) is a decoder layer with full attention over its
own cache, and in serving it is fed the prompt (``QwenMtpContext.keeps_prompt``). This feeds it random
hidden states in 1,024-row chunks, as ``feed_prompt`` does during prefill, and at each depth times single
draft steps (one row through the head, then the guess trimmed) and feeds of two to four rows (the
verified rows a drafting forward hands back). ``--history-rows`` bounds the head's history as
``SGLANG_MLX_MTP_HISTORY_ROWS`` does (change 099).

  python scripts/bench/qwen_mtp_head_depth_probe.py --depths 1024,8192,16384,32768,61440 --out <json>
  python scripts/bench/qwen_mtp_head_depth_probe.py --history-rows 4096 ... --out <json>
  (sglang-101 env; no server may be running)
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
    ap.add_argument("--model", default="mlx-community/Qwen3.6-35B-A3B-4bit")
    ap.add_argument("--draft", default=os.path.expanduser("~/AI/models/mtp-drafts/Qwen3.6-35B-A3B-mtp"))
    ap.add_argument("--depths", default="1024,8192,16384,32768,61440")
    ap.add_argument("--steps", type=int, default=48)
    ap.add_argument("--history-rows", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from sglang.srt.hardware_backend.mlx.qwen_mtp_draft import QwenMtpContext, load_qwen_mtp

    mx.set_cache_limit(4 << 30)
    eng = census.Engine(census.resolve_model_dir(a.model))
    draft = load_qwen_mtp(a.draft, eng.lm)
    ctx = QwenMtpContext(draft)
    ctx.history_rows = a.history_rows
    one = draft._input_embed(mx.array([[1]], dtype=mx.int32)) * draft._input_embed_scale
    width, dtype = one.shape[-1], one.dtype
    mx.random.seed(0)
    res = {"model": a.model, "history_rows": a.history_rows, "depths": []}
    fed = 0
    for depth in [int(d) for d in a.depths.split(",")]:
        t0 = time.perf_counter()
        while fed < depth:
            n = min(1024, depth - fed)
            ctx.commit((mx.random.normal((1, n, width)) * 0.5).astype(dtype), fed)
            ctx._feed_held(mx.random.randint(0, 1000, (n,)).tolist())
            fed += n
        feed_s = time.perf_counter() - t0
        row = {"depth": depth, "cache_rows": ctx._cache_rows(), "feed_s": round(feed_s, 1), "feed_ms": {}}
        for rows in (1, 2, 3, 4):
            hid = (mx.random.normal((1, rows, width)) * 0.5).astype(dtype)
            emb = draft._input_embed(mx.array([[1] * rows], dtype=mx.int32)) * draft._input_embed_scale
            positions = (mx.arange(rows, dtype=mx.int32) + ctx.position)[None, :]
            mx.eval(hid, emb, positions)

            def feed():
                out = draft._forward_hidden(emb, hid, ctx.cache, positions)
                mx.eval(out)
                for entry in ctx.cache:
                    entry.trim(rows)

            for _ in range(8):
                feed()
            ms = []
            for _ in range(a.steps):
                t = time.perf_counter()
                feed()
                ms.append((time.perf_counter() - t) * 1e3)
            row["feed_ms"][rows] = round(statistics.median(ms), 3)
        res["depths"].append(row)
        print(f"head context {depth:>6} ({row['cache_rows']} rows held): {row['feed_ms'][1]:.2f} ms a draft step; "
              "feeds of 2 / 3 / 4 rows " + " / ".join(f"{row['feed_ms'][r]:.2f}" for r in (2, 3, 4))
              + f" ms (fed in {feed_s:.1f} s)", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
