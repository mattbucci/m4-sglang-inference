#!/usr/bin/env python3
"""What one more verify row costs each part of a Qwen4 forward on the GPU (issue #70). Raw MLX.

With the preset's decode kernels on (``--verify-kernels gdn,hc``: patch 094's verify rows
through the GatedDeltaNet and hyper-connection kernels; ``--hc-rows``: the
hyper-connection kernels up to that many rows outside a verify forward), each part runs on R = 1..4 rows, repeated in one graph so the host drops out:

    lm_head     the target's LM head (248,320 rows, 4-bit) and argmax
    moe         one MoE block (router, routed and shared experts)
    gdn         one GatedDeltaNet mixer on its cache
    hc          one hyper-connection read (attn_hyper_connection)
    router      the float32 router matmul alone, all rows in one matmul
    router_rows the same a row at a time, as patch 094's MoE path routes

ms a call, and times the count of that part in a forward.

    python scripts/bench/qwen4_verify_parts.py --verify-kernels gdn,hc --out <json>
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

from sglang.srt.hardware_backend.mlx.gqa_shared_attention import verify_rows  # noqa: E402

FUSIONS = "moe_router,decode_linears,qwen4_hc,qwen4_gdn,qwen4_moe,qwen4_qsa"


def timed(fn, n=24, reps=5):
    out = []
    with verify_rows():
        mx.eval(fn(2))
        for _ in range(reps):
            t0 = time.perf_counter()
            mx.eval(fn(n))
            out.append((time.perf_counter() - t0) * 1e3 / n)
    return round(statistics.median(out), 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--depth", type=int, default=1024)
    ap.add_argument("--rows", default="1,2,3,4")
    ap.add_argument("--verify-kernels", default="",
                    help="SGLANG_MLX_QWEN4_VERIFY_KERNELS: verify rows through these kernels (gdn, hc)")
    ap.add_argument("--hc-rows", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    from sglang.srt.hardware_backend.mlx import qwen4_gdn_kernels, qwen4_hc_kernels

    if a.verify_kernels:
        qwen4_gdn_kernels.VERIFY_ROWS = "gdn" in a.verify_kernels.split(",")
        qwen4_hc_kernels.VERIFY_ROWS = "hc" in a.verify_kernels.split(",")
    if a.hc_rows:
        qwen4_hc_kernels.MAX_ROWS = a.hc_rows
    mx.set_cache_limit(4 << 30)
    model_dir = census.resolve_model_dir(a.model)
    eng = census.Engine(model_dir)
    census.install_fusions(eng.model, FUSIONS.split(","))
    ids = census.prompt_ids(model_dir, a.depth)
    eng.prefill(ids, 1024)
    layers = eng.layers
    gdn_idx = next(i for i, l in enumerate(layers) if l.layer_type == "linear_attention")
    gdn_layer = layers[gdn_idx]
    moe = gdn_layer.mlp
    hc = gdn_layer.attn_hyper_connection
    counts = {
        "lm_head": 1,
        "moe": len(layers),
        "router": len(layers),
        "router_rows": len(layers),
        "gdn": sum(l.layer_type == "linear_attention" for l in layers),
        "hc": 2 * len(layers),
    }
    res = {"depth": a.depth, "verify_kernels": a.verify_kernels, "hc_rows": a.hc_rows, "counts": counts, "rows": {}}
    cache = eng.cache[gdn_idx]
    w = moe.__dict__.get("_sglang_router_w")
    for r in [int(v) for v in a.rows.split(",")]:
        x = (mx.random.normal((1, r, 2048)) * 0.5).astype(mx.bfloat16)
        h = (mx.random.normal((1, r, 4 * 2048)) * 0.5).astype(mx.bfloat16)
        x32 = x.astype(mx.float32)
        mx.eval(x, h, x32)

        def gdn(n):
            outs = []
            for _ in range(n):
                saved = list(cache.cache)
                outs.append(gdn_layer.linear_attn(x, None, cache))
                cache.cache = saved
            return outs

        parts = {
            "lm_head": timed(lambda n: [mx.argmax(eng.lm.lm_head(x + 0.001 * i), axis=-1) for i in range(n)]),
            "moe": timed(lambda n: [moe(x + 0.001 * i) for i in range(n)]),
            "gdn": timed(gdn),
            "hc": timed(lambda n: [hc(h + 0.001 * i)[0] for i in range(n)]),
        }
        if w is not None:
            parts["router"] = timed(lambda n: [(x32 + 0.001 * i) @ w.T for i in range(n)])
            parts["router_rows"] = timed(lambda n: [mx.concatenate(
                [(x32[:, j : j + 1] + 0.001 * i) @ w.T for j in range(r)], axis=1) for i in range(n)])
        res["rows"][str(r)] = parts
        total = {k: round(v * counts[k], 3) for k, v in parts.items()}
        print(f"rows {r}: " + ", ".join(f"{k} {v:.3f} ms (x{counts[k]} = {total[k]:.2f})" for k, v in parts.items()),
              flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
