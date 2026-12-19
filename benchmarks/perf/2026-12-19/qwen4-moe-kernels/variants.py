#!/usr/bin/env python3
"""Variants of the MoE decode kernels on one loaded Qwen4, raw MLX, the preset's other folds and
kernels on (patches 030, 086, 088, 089). For each arm, from a fresh 24-token prefill: the pipelined
step's host split (as host_split.py) and the synchronous step (mx.eval every token).

Arms: off (patch 030's block), then the kernels with expert banks bound as their first expert
("views") or whole ("full"), at up / down rows a simdgroup. Order in --arms; repeat names for ABBA.

  python variants.py --arms off,views-2-2,full-2-2,views-4-4,off --out variants.jsonl
  (sglang-100-qwen4 env, repo root as the working directory)
"""
import argparse, json, os, statistics, sys, time
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import mlx_decode_census as c
from sglang.srt.hardware_backend.mlx import qwen4_moe_kernels as mk

ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="off,views-2-2,full-2-2,off")
ap.add_argument("--depth", type=int, default=24)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--host-delay-ms", default="0", help="comma list: host busy time added to each step after async_eval")
ap.add_argument("--out", default="")
a = ap.parse_args()
mx.set_cache_limit(4 * 2**30)
d = c.resolve_model_dir("mlx-community/Qwen4-35B-A3B-4bit")
eng = c.Engine(d)
fused = c.install_fusions(eng.model, ["moe_router", "decode_linears", "qwen4_hc", "qwen4_gdn"])
ids = c.prompt_ids(d, a.depth)
blocks = [m for _, m in eng.model.named_modules() if mk._is_qwen4_moe(type(m))]


def set_arm(arm):
    for b in blocks:
        if type(b) in mk._swapped.values():
            b.__class__ = type(b).__bases__[0]
        b.__dict__.pop("_sglang_moe_launches", None)
    if arm == "off":
        return
    binding, up, down = arm.split("-")
    mk._BANK_VIEWS = binding == "views"
    mk._UP_ROWS, mk._DOWN_ROWS = int(up), int(down)
    assert mk.patch_qwen4_moe(eng.model) == len(blocks)


def spin(ms):
    end = time.perf_counter() + ms / 1e3
    while time.perf_counter() < end:
        pass


def measure(arm, delay):
    set_arm(arm)
    eng.new_cache()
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
        spin(delay)
        t2b = time.perf_counter()
        nxt.item()
        t3 = time.perf_counter()
        build.append((t1 - t0) * 1e3); submit.append((t2 - t1) * 1e3)
        wait.append((t3 - t2b) * 1e3); total.append((t3 - t0) * 1e3)
        nxt = ahead
    mx.eval(nxt)
    sync = []
    for _ in range(64):
        t0 = time.perf_counter()
        nxt = eng.step_full(nxt)
        mx.eval(nxt)
        sync.append((time.perf_counter() - t0) * 1e3)
    if arm != "off":
        assert all(b.__dict__["_sglang_moe_launches"] for b in blocks), "a block took the stock forward"
    med = lambda v: round(statistics.median(v), 3)
    return {"arm": arm, "host_delay_ms": delay, "depth": a.depth, "steps": a.steps,
            "mlx_env": " ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("MLX_MAX_")),
            "build_ms": med(build), "async_eval_ms": med(submit), "wait_ms": med(wait), "step_ms": med(total),
            "sync_step_ms": med(sync)}


for arm in a.arms.split(","):
  for delay in [float(v) for v in a.host_delay_ms.split(",")]:
    row = measure(arm, delay)
    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
