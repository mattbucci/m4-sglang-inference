#!/usr/bin/env python3
"""Patch 090's expert kernels on qwen36's MoE blocks, raw MLX, before any serving work.

Qwen3.6-35B-A3B has Qwen4's expert shapes (256 experts, top 8, 512 wide, a shared expert, hidden
2,048), but its router and shared-expert gate are 8-bit and fold into one launch (patches 030 and
032). This probe keeps that routing and runs the experts through 090's two kernels without their
shared-gate row:
- **exact**: the kernel block against the preset's block on decode rows of every layer, bit for bit;
- **step**: the pipelined full-model decode step (as ``mlx_host_delay_probe.py`` times it) with the
  kernels off and on, in the order of ``--arms``.

  python scripts/bench/qwen36_moe_kernels_probe.py --arms off,on,on,off --depths 24,8192 --out <json>

The preset's folds are on (``moe_router``, ``gdn_front``, ``decode_linears``) with five-part
submission. No server may be running.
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

from sglang.srt.hardware_backend.mlx import qwen4_moe_kernels as mk  # noqa: E402
from sglang.srt.hardware_backend.mlx.fused_linears import decode_linears  # noqa: E402
from sglang.srt.hardware_backend.mlx.moe.fused_router import fused_route  # noqa: E402

_UP = (mk._UP_SOURCE
       .replace("if (b == 0) {", "if (HAS_EG && b == 0) {")
       .replace("    b -= 1;\n", "    b -= HAS_EG;\n"))
assert _UP != mk._UP_SOURCE
_kernels = {}
STATE = {"on": False}


def kernels():
    if not _kernels:
        _kernels["up"] = mx.fast.metal_kernel(
            name="probe_qwen36_experts_up",
            input_names=["x", "inds", "g_w", "g_s", "g_b", "u_w", "u_s", "u_b",
                         "sg_w", "sg_s", "sg_b", "su_w", "su_s", "su_b", "eg_w", "eg_s", "eg_b"],
            output_names=["act", "sgate"], header=mk._HEADER, source=_UP)
        _kernels["down"] = mx.fast.metal_kernel(
            name="probe_qwen36_experts_down",
            input_names=["act", "inds", "scores", "sgate", "d_w", "d_s", "d_b", "sd_w", "sd_s", "sd_b"],
            output_names=["y"], header=mk._HEADER, source=mk._DOWN_SOURCE)
    return _kernels["up"], _kernels["down"]


def build(m, x):
    sm, sh = m.switch_mlp, m.shared_expert
    k = x.shape[-1]
    e, n = sm.gate_proj.weight.shape[0], sm.gate_proj.weight.shape[1]
    ok = (all(mk._quantized(p, (e, n, k // 8)) for p in (sm.gate_proj, sm.up_proj))
          and mk._quantized(sm.down_proj, (e, k, n // 8))
          and all(mk._quantized(p, (n, k // 8)) for p in (sh.gate_proj, sh.up_proj))
          and mk._quantized(sh.down_proj, (k, n // 8)))
    if not ok:
        raise SystemExit(f"layout not as expected on {type(m).__name__}")
    q = lambda p: (p.weight, p.scales, p.biases)
    # The shared-gate row is skipped (HAS_EG 0); its inputs are bound to the shared gate weights.
    up_consts = (*q(sm.gate_proj), *q(sm.up_proj), *q(sh.gate_proj), *q(sh.up_proj), *q(sh.gate_proj))
    down_consts = (*q(sm.down_proj), *q(sh.down_proj))
    up = dict(template=[("T", x.dtype), ("K", k), ("N", n), ("GS", 64), ("TOPK", m.top_k),
                        ("ROWS", mk._UP_ROWS), ("NSG", 2), ("HAS_EG", 0)],
              grid=(32, 2 * (m.top_k + 1) * (n // (2 * mk._UP_ROWS)), 1), threadgroup=(32, 2, 1),
              output_shapes=[(m.top_k + 1, n), (1,)], output_dtypes=[x.dtype, x.dtype])
    down = dict(template=[("T", x.dtype), ("I", n), ("H", k), ("GS", 64), ("TOPK", m.top_k),
                          ("ROWS", mk._DOWN_ROWS)],
                grid=(32, (m.top_k + 1) * (k // mk._DOWN_ROWS), 1), threadgroup=(32, m.top_k + 1, 1),
                output_shapes=[(1, 1, k)], output_dtypes=[x.dtype])
    return up, down, up_consts, down_consts


def kernel_block(m, x):
    launch = m.__dict__.get("_probe_launch")
    if launch is None:
        launch = build(m, x)
        object.__setattr__(m, "_probe_launch", launch)
    up_kw, down_kw, up_consts, down_consts = launch
    up, down = kernels()
    logits, sgate = decode_linears((m.gate, m.shared_expert_gate), x)
    inds, scores = fused_route(logits, m.top_k)
    inds, scores = inds.reshape(-1), scores.reshape(-1)
    act, _ = up(inputs=[x, inds, *up_consts], **up_kw)
    (y,) = down(inputs=[act, inds, scores, sgate.reshape(-1), *down_consts], **down_kw)
    return y


def _call(self, x, target_verify=False):
    if STATE["on"] and not target_verify and x.ndim == 3 and x.shape[:2] == (1, 1):
        return kernel_block(self, x)
    return self._probe_base_call(x, target_verify)


def patch(model):
    blocks, swapped = [], {}
    for _, mod in model.named_modules():
        cls = type(mod)
        if not any(c.__name__ == "Qwen3_5MoeSparseMoeBlock" for c in cls.__mro__):
            continue
        if cls not in swapped:
            swapped[cls] = type(f"Probe{cls.__name__}", (cls,), {"__call__": _call, "_probe_base_call": cls.__call__})
        mod.__class__ = swapped[cls]
        blocks.append(mod)
    return blocks


def exact(blocks, rows):
    mx.random.seed(0)
    worst, equal, total = 0.0, 0, 0
    for scale in (0.1, 0.5, 2.0):
        for _ in range(rows):
            x = (mx.random.normal((1, 1, 2048)) * scale).astype(mx.bfloat16)
            for b in blocks:
                STATE["on"] = False
                ref = b(x)
                STATE["on"] = True
                got = b(x)
                mx.eval(ref, got)
                total += 1
                equal += bool(mx.array_equal(ref, got).item())
                worst = max(worst, mx.abs(ref.astype(mx.float32) - got.astype(mx.float32)).max().item())
    STATE["on"] = False
    return {"blocks_equal": equal, "blocks": total, "max_abs_diff": worst}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3.6-35B-A3B-4bit")
    ap.add_argument("--arms", default="off,on,on,off")
    ap.add_argument("--depths", default="24,8192")
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--exact-rows", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    mx.set_cache_limit(4 * 2**30)
    model_dir = census.resolve_model_dir(a.model)
    eng = census.Engine(model_dir)
    census.install_fusions(eng.model, ["moe_router", "gdn_front", "decode_linears"])
    from sglang.srt.hardware_backend.mlx.decode_submit import patch_decode_submit_layers

    patch_decode_submit_layers(layers=eng.layers, parts=5)
    blocks = patch(eng.model)
    res = {"model": a.model, "blocks": len(blocks), "exact": exact(blocks, a.exact_rows), "depths": []}
    print(f"{len(blocks)} blocks; exact: {res['exact']}", flush=True)

    depths = [int(d) for d in a.depths.split(",")]
    ids = census.prompt_ids(model_dir, max(depths) + 8)
    arms = a.arms.split(",")
    for depth in depths:
        STATE["on"] = False
        eng.prefill(ids[:depth], 1024)
        y = mx.array([ids[depth - 1]], dtype=mx.int32)
        y, _ = pipelined(eng.step_full, y, 16, 0.0)
        row = {"depth": depth, "arms": []}
        for arm in arms:
            STATE["on"] = arm == "on"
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
