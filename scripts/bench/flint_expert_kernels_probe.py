#!/usr/bin/env python3
"""Flint's routed and shared experts on a decode row in two kernels, raw MLX, before any serving work.

With patch 036's fused router and combine and five-part submission (the `flint` preset), the pipelined
full-model step with the expert kernels off and on, in the order of ``--arms``. The install checks every
block against its own call bit for bit and reports how many blocks took the kernels.

  python scripts/bench/flint_expert_kernels_probe.py --model RecursiveSI/flint-int4 --out <json>

No server may be running.
"""
import argparse
import json
import os
import statistics
import sys

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_decode_census as census  # noqa: E402
from mlx_host_delay_probe import pipelined  # noqa: E402

from sglang.srt.hardware_backend.mlx.moe import flint_expert_kernels as fk  # noqa: E402
from sglang.srt.hardware_backend.mlx.moe.fused_flint_block import patch_flint_moe_blocks  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="RecursiveSI/flint-int4")
    ap.add_argument("--arms", default="off,on,on,off,off,on")
    ap.add_argument("--depths", default="24,8192")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    mx.set_cache_limit(4 * 2**30)
    model_dir = census.resolve_model_dir(a.model)
    eng = census.Engine(model_dir)
    fused = patch_flint_moe_blocks(eng.model)
    from sglang.srt.hardware_backend.mlx.decode_submit import patch_decode_submit_layers

    patch_decode_submit_layers(layers=eng.layers, parts=5)
    swapped = fk.patch_flint_expert_kernels(eng.model)
    blocks = [m for _, m in eng.model.named_modules() if "_sglang_expert_launch" in m.__dict__]
    launches = {id(b): b.__dict__["_sglang_expert_launch"] for b in blocks}
    print(f"036 blocks {fused}; expert kernels on {swapped} blocks, {launches and next(iter(launches.values())).bits} bits", flush=True)

    def set_arm(on):
        for b in blocks:
            object.__setattr__(b, "_sglang_expert_launch", launches[id(b)] if on else None)

    res = {"model": a.model, "fused_036": fused, "expert_kernel_blocks": swapped, "depths": []}
    depths = [int(d) for d in a.depths.split(",")]
    ids = census.prompt_ids(model_dir, max(depths) + 8)
    for depth in depths:
        set_arm(False)
        eng.prefill(ids[:depth], 1024)
        y = mx.array([ids[depth - 1]], dtype=mx.int32)
        y, _ = pipelined(eng.step_full, y, 16, 0.0)
        row = {"depth": depth, "arms": []}
        for arm in a.arms.split(","):
            set_arm(arm == "on")
            y, _ = pipelined(eng.step_full, y, 16, 0.0)
            y, ms = pipelined(eng.step_full, y, a.steps, 0.0)
            med = statistics.median(ms)
            row["arms"].append({"arm": arm, "ms": round(med, 3)})
            print(f"depth {depth}: {arm:>3} {med:.3f} ms a step", flush=True)
        res["depths"].append(row)
        mx.clear_cache()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
