#!/usr/bin/env python3
"""Per-visit cost of an Inkling 2 full-attention visit at depth (patch 047 kernels).

Times one global-attention visit at Inkling's shapes (24 query heads, 8 KV heads,
head 128, relative extent 1024), evaluated alone the way a decode step meets its
layers, for one row (plain decode) and four rows (a three-draft DSpark verify):

  stock  one row: mlx-lm's call (dense bias mask into MLX's vector SDPA);
         four rows: rows_attention with MLX's own block count
  deep   rows_attention with the depth-aware block count (no slice over 128 keys)

Run on a quiet GPU (no server). Needs the inkling2 env.

  python scripts/bench/inkling2_deep_attention_bench.py --depths 32768,131072 --out out.json
"""
import argparse
import importlib
import json
import os
import time

import mlx.core as mx

HQ, HKV, D, R = 24, 8, 128, 1024


def visit_inputs(keys, rows, seed=0):
    mx.random.seed(seed)
    q = (mx.random.normal((1, HQ, rows, D)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((1, HKV, keys, D)) * 0.5).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, keys, D)).astype(mx.bfloat16)
    rel = (mx.random.normal((1, rows, HQ, R)) * 0.3).astype(mx.bfloat16)
    sinks = mx.random.normal((1, rows, HQ)).astype(mx.bfloat16)
    mx.eval(q, k, v, rel, sinks)
    return q, k, v, rel, sinks


def stock_one_row(q, k, v, rel, sinks):
    """mlx-lm's one-row path (inkling2 layers._attention, L == 1, B == 1)."""
    from mlx_lm.models.inkling2 import layers

    keys = k.shape[2]

    class _Cache:
        offset = keys

    from types import SimpleNamespace

    attn = SimpleNamespace(scaling=D**-0.5, sliding_window=0)
    return layers.Attention._attention(attn, q, k, v, rel, sinks, _Cache())


def timed(fn, iters):
    for _ in range(3):
        mx.eval(fn())
    t0 = time.perf_counter()
    for _ in range(iters):
        mx.eval(fn())
    return (time.perf_counter() - t0) / iters * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--depths", default="32768,65536,131072,262144")
    ap.add_argument("--iters", type=int, default=40)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows_out = []
    for keys in (int(x) for x in a.depths.split(",")):
        for rows in (1, 4):
            q, k, v, rel, sinks = visit_inputs(keys, rows)
            arms = {}
            for arm in ("stock", "deep"):
                os.environ["SGLANG_MLX_INKLING_DEEP_BLOCKS"] = "1" if arm == "deep" else "0"
                from sglang.srt.hardware_backend.mlx import inkling2_verify_attention as va

                va = importlib.reload(va)
                if rows == 1 and arm == "stock":
                    fn = lambda: stock_one_row(q, k, v, rel, sinks)
                else:
                    fn = lambda: va.rows_attention(q, k, v, rel, sinks, scale=D**-0.5, window=0)
                    if fn() is None:
                        arms[arm] = None
                        continue
                arms[arm] = round(timed(fn, a.iters), 3)
            kv_gb = 2 * HKV * keys * D * 2 / 1e9
            row = {"keys": keys, "rows": rows, "stock_ms": arms["stock"], "deep_ms": arms["deep"],
                   "deep_gb_s": round(kv_gb / (arms["deep"] / 1000), 1) if arms["deep"] else None,
                   "stock_gb_s": round(kv_gb / (arms["stock"] / 1000), 1) if arms["stock"] else None}
            print(row, flush=True)
            rows_out.append(row)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"device": mx.device_info().get("architecture"), "rows": rows_out}, fh, indent=1)


if __name__ == "__main__":
    main()
