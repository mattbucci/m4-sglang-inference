#!/usr/bin/env python3
"""Qwen4's one-row step with patch 097's router kernel against patch 090's float32 router copy, on one
loaded model, raw MLX (preset folds and kernels, five-part submission). Arms in --arms order, pooled.

  python router_ab.py --arms copy,kernel,kernel,copy --out router-ab.json   (sglang-100-qwen4, repo root)
"""
import argparse, json, statistics, sys
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import mlx_decode_census as census
from mlx_host_delay_probe import pipelined
from sglang.srt.hardware_backend.mlx import qwen4_moe_kernels as mk

ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="copy,kernel,kernel,copy,copy,kernel")
ap.add_argument("--depths", default="24,8192")
ap.add_argument("--steps", type=int, default=128)
ap.add_argument("--out", required=True)
a = ap.parse_args()
mx.set_cache_limit(4 * 2**30)
d = census.resolve_model_dir("mlx-community/Qwen4-35B-A3B-4bit")
eng = census.Engine(d)
census.install_fusions(eng.model, ["moe_router", "decode_linears", "qwen4_hc", "qwen4_gdn", "qwen4_moe", "qwen4_qsa"])
from sglang.srt.hardware_backend.mlx.decode_submit import patch_decode_submit_layers
patch_decode_submit_layers(layers=eng.layers, parts=5)
blocks = [m for _, m in eng.model.named_modules() if mk._is_qwen4_moe(type(m))]
copies = {id(b): b.gate.weight.astype(mx.float32) for b in blocks}
mx.eval(list(copies.values()))


def set_arm(arm):
    for b in blocks:
        b.__dict__.pop("_sglang_moe_launches", None)
        object.__setattr__(b, "_sglang_moe_router", "kernel" if arm == "kernel" else copies[id(b)])


ids = census.prompt_ids(d, max(int(x) for x in a.depths.split(",")) + 8)
res = {"depths": []}
for depth in [int(x) for x in a.depths.split(",")]:
    set_arm("copy")
    eng.prefill(ids[:depth], 1024)
    y = mx.array([ids[depth - 1]], dtype=mx.int32)
    y, _ = pipelined(eng.step_full, y, 16, 0.0)
    pooled = {}
    for arm in a.arms.split(","):
        set_arm(arm)
        y, _ = pipelined(eng.step_full, y, 8, 0.0)
        y, ms = pipelined(eng.step_full, y, a.steps, 0.0)
        pooled.setdefault(arm, []).append(round(statistics.median(ms), 3))
        print(f"depth {depth}: {arm:>6} {statistics.median(ms):.3f} ms a step", flush=True)
    res["depths"].append({"depth": depth, "ms": pooled})
    mx.clear_cache()
json.dump(res, open(a.out, "w"), indent=1)
