#!/usr/bin/env python3
"""GPU time of one Qwen4 MoE block on R verify rows (patch 094, issue #70). Raw MLX.

The real model's first MoE block, repeated in one graph so the host drops out, on rows
that are random (routing as unrelated tokens) and rows that repeat one token (every
expert shared), through the kernels (with SGLANG_MLX_QWEN4_VERIFY_KERNELS) and through
patch 030's stock path.

    python scripts/bench/qwen4_moe_rows_bench.py --out <json>   (sglang-100-qwen4 env)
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

from sglang.srt.hardware_backend.mlx import qwen4_moe_kernels as mk  # noqa: E402
from sglang.srt.hardware_backend.mlx.gqa_shared_attention import verify_rows  # noqa: E402


def timed(fn, n=32, reps=7):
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
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    eng = census.Engine(census.resolve_model_dir(a.model))
    census.install_fusions(eng.model, ["moe_router", "decode_linears", "qwen4_moe"])
    block = eng.layers[0].mlp
    res = {}
    for r in (1, 2, 3, 4):
        row = {}
        for shape in ("random", "repeated"):
            if shape == "random":
                x = (mx.random.normal((1, r, 2048)) * 0.5).astype(mx.bfloat16)
            else:
                x = mx.repeat((mx.random.normal((1, 1, 2048)) * 0.5).astype(mx.bfloat16), r, axis=1)
            mx.eval(x)
            for arm in ("stock", "kernels"):
                if r == 1 and arm != "stock":
                    continue
                mk.VERIFY_ROWS = arm != "stock" or r == 1
                block.__dict__.pop("_sglang_moe_launches", None)
                row[f"{shape}-{arm}"] = timed(lambda n: [block(x + 0.0001 * i) for i in range(n)])
        res[str(r)] = row
        print(f"rows {r}: " + ", ".join(f"{k} {v:.3f}" for k, v in row.items()), flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
