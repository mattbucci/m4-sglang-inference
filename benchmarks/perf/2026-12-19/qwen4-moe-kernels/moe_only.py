#!/usr/bin/env python3
"""The 40 MoE blocks of Qwen4 alone, on one decode row each: Python build, mx.async_eval (MLX walks and
encodes) and the rest of a synchronous eval, for patch 030's block against the kernels. Raw MLX.

  python moe_only.py --arms off,on,on,off   (sglang-100-qwen4 env, repo root as the working directory)
"""
import argparse, json, statistics, sys, time
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import mlx_decode_census as c
from sglang.srt.hardware_backend.mlx import qwen4_moe_kernels as mk

ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="off,on,on,off")
ap.add_argument("--iters", type=int, default=200)
ap.add_argument("--out", default="")
a = ap.parse_args()
mx.set_cache_limit(4 * 2**30)
d = c.resolve_model_dir("mlx-community/Qwen4-35B-A3B-4bit")
eng = c.Engine(d)
c.install_fusions(eng.model, ["moe_router", "decode_linears", "qwen4_hc", "qwen4_gdn"])
blocks = [m for _, m in eng.model.named_modules() if mk._is_qwen4_moe(type(m))]
mx.random.seed(0)
xs = [(mx.random.normal((1, 1, 2048)) * 0.5).astype(mx.bfloat16) for _ in range(8)]
mx.eval(xs)


def set_arm(arm):
    for b in blocks:
        if type(b) in mk._swapped.values():
            b.__class__ = type(b).__bases__[0]
        b.__dict__.pop("_sglang_moe_launches", None)
    if arm == "on":
        mk.patch_qwen4_moe(eng.model)


for arm in a.arms.split(","):
    set_arm(arm)
    build, enc, rest = [], [], []
    for i in range(a.iters + 20):
        x = xs[i % len(xs)]
        t0 = time.perf_counter()
        outs = [b(x) for b in blocks]
        t1 = time.perf_counter()
        mx.async_eval(outs)
        t2 = time.perf_counter()
        mx.eval(outs)
        t3 = time.perf_counter()
        if i >= 20:
            build.append((t1 - t0) * 1e3); enc.append((t2 - t1) * 1e3); rest.append((t3 - t2) * 1e3)
    med = lambda v: round(statistics.median(v), 3)
    row = {"arm": arm, "blocks": len(blocks), "build_ms": med(build), "async_eval_ms": med(enc),
           "rest_ms": med(rest), "total_ms": round(med(build) + med(enc) + med(rest), 3)}
    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
