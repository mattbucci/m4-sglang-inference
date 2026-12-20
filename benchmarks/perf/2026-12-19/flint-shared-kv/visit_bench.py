#!/usr/bin/env python3
"""One decode query against Flint's full-attention cache (32 query heads on 4 KV heads of 128), raw MLX,
synthetic tensors (issue #26). Thirteen independent layers a step, as Flint has: ms a visit, and the bus
time of its key and value bytes (243 GB/s, benchmarks/perf/2026-11-13/ceiling/).

Arms: MLX's SDPA at the block count patch 073 asks for (``MLX_SDPA_BLOCKS``), and patch 069's shared-load
kernel (gqa_shared_attention.shared_rows_attention) carrying 2, 4 or 8 query heads a simdgroup over one
key load, its head-width floor lifted.
  python visit_bench.py --out <json>   (sglang-100 env, repo root)"""
import argparse, json, os, statistics, time
import mlx.core as mx
from sglang.srt.hardware_backend.mlx import gqa_shared_attention as gq

ap = argparse.ArgumentParser()
ap.add_argument("--depths", default="32768,65536,131072")
ap.add_argument("--layers", type=int, default=13)
ap.add_argument("--reps", type=int, default=7)
ap.add_argument("--out", required=True)
a = ap.parse_args()
HQ, HKV, D = 32, 4, 128
scale = D ** -0.5


def blocks_for(keys):
    # Patch 073's rule for narrow heads: about 170 keys a block.
    return 192 if keys <= 40000 else (384 if keys <= 80000 else 768)


def timed(fn):
    mx.eval(fn())
    out = []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        mx.eval(fn())
        out.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(out)


gq.MIN_HEAD_WIDTH = 64
gq.MIN_KEYS = 1
res = []
for s in [int(v) for v in a.depths.split(",")]:
    mx.random.seed(0)
    qs = [(mx.random.normal((1, HQ, 1, D)) * 0.5).astype(mx.bfloat16) for _ in range(a.layers)]
    ks = [(mx.random.normal((1, HKV, s, D)) * 0.5).astype(mx.bfloat16) for _ in range(a.layers)]
    vs = [(mx.random.normal((1, HKV, s, D)) * 0.5).astype(mx.bfloat16) for _ in range(a.layers)]
    mx.eval(qs, ks, vs)
    bus_ms = a.layers * 2 * HKV * s * D * 2 / 243e9 * 1e3
    row = {"keys": s, "bus_ms_13": round(bus_ms, 3)}
    os.environ["MLX_SDPA_BLOCKS"] = str(blocks_for(s))
    ref = [mx.fast.scaled_dot_product_attention(q, k, v, scale=scale) for q, k, v in zip(qs, ks, vs)]
    row["mlx_ms_13"] = round(timed(lambda: [mx.fast.scaled_dot_product_attention(q, k, v, scale=scale)
                                             for q, k, v in zip(qs, ks, vs)]), 3)
    os.environ.pop("MLX_SDPA_BLOCKS")
    mx.eval(ref)
    for heads in (2, 4, 8):
        gq.HEADS_PER_GROUP = heads
        outs = [gq.shared_rows_attention(q, k, v, scale=scale) for q, k, v in zip(qs, ks, vs)]
        if outs[0] is None:
            row[f"shared{heads}_ms_13"] = None
            continue
        mx.eval(outs)
        err = max(float(mx.abs(o.astype(mx.float32) - r.astype(mx.float32)).max()) for o, r in zip(outs, ref))
        row[f"shared{heads}_ms_13"] = round(timed(lambda: [gq.shared_rows_attention(q, k, v, scale=scale)
                                                          for q, k, v in zip(qs, ks, vs)]), 3)
        row[f"shared{heads}_max_err"] = err
    print(json.dumps(row), flush=True)
    res.append(row)
json.dump(res, open(a.out, "w"), indent=1)
