#!/usr/bin/env python3
"""Is a preset's decode step paced by the host or the GPU? Raw MLX, no server (issue #25).

A pipelined decode loop builds step N+1 and hands it to the GPU while step N runs. Spinning a fixed
host delay after each hand-over shows which side paces the step:
- **GPU-paced:** the step time does not move until the delay passes the host's slack.
- **Host-paced:** the step time grows by the delay at once.

The slack is the largest delay that costs nothing. Fewer launches pay only on a host-paced step; a
GPU-paced one needs less GPU work.

  python scripts/bench/mlx_host_delay_probe.py --model mlx-community/Qwen3.6-35B-A3B-4bit \\
      --fuse moe_router,gdn_front,decode_linears --depths 24,8192 --out <json>
  python scripts/bench/mlx_host_delay_probe.py --model mlx-community/flint-oQ8e --fuse flint_moe ...

`--fuse` takes the census's names (mlx_decode_census.install_fusions) and `flint_moe`; the step is
submitted in `--submit-parts` parts, as the presets set SGLANG_MLX_DECODE_SUBMIT_PARTS. No server may
be running.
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


def spin(ms: float) -> None:
    end = time.perf_counter() + ms / 1e3
    while time.perf_counter() < end:
        pass


def pipelined(step, y, n, delay_ms):
    """n pipelined steps with ``delay_ms`` of host work after each hand-over; ms a step."""
    nxt = step(y)
    mx.async_eval(nxt)
    out = []
    for _ in range(n):
        t0 = time.perf_counter()
        ahead = step(nxt)
        mx.async_eval(ahead)
        spin(delay_ms)
        nxt.item()
        out.append((time.perf_counter() - t0) * 1e3)
        nxt = ahead
    mx.eval(nxt)
    return nxt, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--fuse", default="")
    ap.add_argument("--submit-parts", type=int, default=5)
    ap.add_argument("--depths", default="24,8192")
    ap.add_argument("--delays", default="0,1,2,3,4,6")
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--cache-limit-gb", type=float, default=4.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    mx.set_cache_limit(int(a.cache_limit_gb * 2**30))
    model_dir = census.resolve_model_dir(a.model)
    eng = census.Engine(model_dir)
    names = [f for f in a.fuse.split(",") if f]
    fused = census.install_fusions(eng.model, [f for f in names if f != "flint_moe"])
    if "flint_moe" in names:
        from sglang.srt.hardware_backend.mlx.moe.fused_flint_block import patch_flint_moe_blocks

        fused["flint_moe"] = patch_flint_moe_blocks(eng.model)
        print(f"fusion flint_moe: patched {fused['flint_moe']}", flush=True)
    if a.submit_parts > 1:
        from sglang.srt.hardware_backend.mlx.decode_submit import patch_decode_submit_layers

        fused["submit_parts"] = patch_decode_submit_layers(layers=eng.layers, parts=a.submit_parts)
    depths = [int(d) for d in a.depths.split(",")]
    delays = [float(v) for v in a.delays.split(",")]
    ids = census.prompt_ids(model_dir, max(depths) + 8)
    res = {"model": a.model, "fusions": {k: str(v) for k, v in fused.items()}, "submit_parts": a.submit_parts,
           "steps": a.steps, "depths": []}
    for depth in depths:
        eng.prefill(ids[:depth], 1024)
        y = mx.array([ids[depth - 1]], dtype=mx.int32)
        y, _ = pipelined(eng.step_full, y, 16, 0.0)
        row = {"depth": depth, "ms": {}}
        # Delays ascending then descending, pooled: the cache deepens as the loop runs.
        pooled = {d: [] for d in delays}
        for d in delays + delays[::-1]:
            y, ms = pipelined(eng.step_full, y, a.steps // 2, d)
            pooled[d].extend(ms)
        base = statistics.median(pooled[delays[0]])
        for d in delays:
            med = statistics.median(pooled[d])
            row["ms"][str(d)] = round(med, 3)
            print(f"depth {depth}: +{d:g} ms host work a step -> {med:.2f} ms a step ({med - base:+.2f})", flush=True)
        res["depths"].append(row)
        mx.clear_cache()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
