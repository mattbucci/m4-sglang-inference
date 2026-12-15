#!/usr/bin/env python3
"""Where a pipelined Qwen4 decode step spends its wall time on the host: building the lazy graph in
Python, handing it to mx.async_eval (MLX walks the graph and encodes its Metal commands on the calling
thread), and waiting for the previous step's token. A step whose wait is near zero is bound by the host.

  python host_split.py [--fuse moe_router,qwen4_step,decode_linears] [--depth 24] [--steps 200]
  (sglang-100-qwen4 env, repo root as the working directory)
"""
import argparse, json, statistics, sys, time
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import mlx_decode_census as c

ap = argparse.ArgumentParser()
ap.add_argument("--fuse", default="")
ap.add_argument("--depth", type=int, default=24)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--out", default="")
a = ap.parse_args()
mx.set_cache_limit(4 * 2**30)
d = c.resolve_model_dir("mlx-community/Qwen4-35B-A3B-4bit")
eng = c.Engine(d)
fused = c.install_fusions(eng.model, [f for f in a.fuse.split(",") if f.strip()])
ids = c.prompt_ids(d, a.depth)
eng.prefill(ids, 2048)
y = mx.array([ids[-1]], dtype=mx.int32)
y, _ = c.loop_pipelined(eng.step_full, y, 32)

nxt = eng.step_full(y)
mx.async_eval(nxt)
build, submit, wait, total = [], [], [], []
for _ in range(a.steps):
    t0 = time.perf_counter()
    ahead = eng.step_full(nxt)
    t1 = time.perf_counter()
    mx.async_eval(ahead)
    t2 = time.perf_counter()
    nxt.item()
    t3 = time.perf_counter()
    build.append((t1 - t0) * 1e3); submit.append((t2 - t1) * 1e3); wait.append((t3 - t2) * 1e3); total.append((t3 - t0) * 1e3)
    nxt = ahead
mx.eval(nxt)
import os
row = {"fuse": a.fuse, "fused": fused, "depth": a.depth, "steps": a.steps,
       "mlx_env": " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("MLX_MAX_")),
       "build_ms": round(statistics.median(build), 3), "async_eval_ms": round(statistics.median(submit), 3),
       "wait_ms": round(statistics.median(wait), 3), "step_ms": round(statistics.median(total), 3)}
print(json.dumps(row))
if a.out:
    with open(a.out, "a") as fh:
        fh.write(json.dumps(row) + "\n")
