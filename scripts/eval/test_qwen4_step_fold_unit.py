#!/usr/bin/env python3
"""Unit test for patch 086 (Qwen4's hyper-connection kernels and its MoE block in the
fused router). A tiny random Qwen4 built from mlx-lm's own classes; no download, no
server.

  1. Kernels against a float64 reference, in float32 and bf16: mix_pre (the silu'd
     low-rank input and the inject gates), mix_post (the stream mean of
     sigmoid(up) * normed), inject_streams (hyper + x * gate per stream), for one
     decode row and for a batch of prefill rows.
  2. Swap: on float32 weights (no intermediate rounding for the stock chain to differ
     by) the patched model gives the stock logits for a prompt and for decode steps on
     its cache, and leaves every cache as the stock forward does. In bf16 the two stay
     within the dtype's rounding of each other.
  3. Scope: the swap is idempotent, counts what it swapped, leaves the final mixer
     (no inject gates) and a non-Qwen4 module alone, and refuses a class whose stock
     forward is not the one it restates.
  4. The fused router takes Qwen4's SparseMoeBlock: same output as the stock block on
     float32 weights.
  5. Linear groups on a 4-bit tiny model: the GatedDeltaNet, attention and shared-expert
     sets fold once per decode step, logits and caches are bit-identical to the
     separate calls, several rows keep the separate calls, a member handed another
     input answers for it, and the sets are found under the other folds' classes.

  python scripts/eval/test_qwen4_step_fold_unit.py   (sglang-101-qwen4 env)
"""
import copy
import os
import sys

import numpy as np

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_tiny_config import CFG  # noqa: E402

import importlib.util  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.qwen4_exp") is None:
    print("SKIP: this env's mlx-lm has no qwen4_exp (run in sglang-101-qwen4)")
    raise SystemExit(0)

from mlx_lm.models.qwen4_exp.config import ModelArgs  # noqa: E402
from mlx_lm.models.qwen4_exp.model import Model  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen4_step as qs  # noqa: E402
from sglang.srt.hardware_backend.mlx.moe import fused_router as fr  # noqa: E402

fails = []
count = 0
TOL = {mx.float32: 2e-5, mx.bfloat16: 2**-6}


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    detail = "" if cond else str(detail)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")


def f64(a):
    return np.array(a.astype(mx.float32)).astype(np.float64)


def rel(got, want):
    got, want = f64(got), np.asarray(want, dtype=np.float64)
    return float(np.abs(got - want).max() / max(1e-9, np.abs(want).max()))


def sigmoid(v):
    return 1.0 / (1.0 + np.exp(-v))


print("1. kernels")
rng = np.random.RandomState(0)
HC, D, L = 4, 64, 16
for dtype in (mx.float32, mx.bfloat16):
    for lead in ((1, 1), (2, 7)):
        down = mx.array(rng.randn(*lead, L + HC).astype(np.float32) * 3).astype(dtype)
        w, gate = qs.mix_pre(down, L, HC)
        dn = f64(down)
        v = dn[..., :L] / HC
        ok = (w.shape == (*lead, L) and gate.shape == (*lead, HC) and w.dtype == dtype
              and rel(w, v * sigmoid(v)) < TOL[dtype] and rel(gate, 2 * sigmoid(dn[..., L:] / HC)) < TOL[dtype])
        check(f"mix_pre {dtype} rows {lead}", ok, (rel(w, v * sigmoid(v)), rel(gate, 2 * sigmoid(dn[..., L:] / HC))))

        up = mx.array(rng.randn(*lead, HC * D).astype(np.float32) * 2).astype(dtype)
        normed = mx.array(rng.randn(*lead, HC * D).astype(np.float32)).astype(dtype)
        mixed = qs.mix_post(up, normed, HC, D)
        want = (sigmoid(f64(up)) * f64(normed)).reshape(*lead, HC, D).mean(axis=-2)
        check(f"mix_post {dtype} rows {lead}", mixed.shape == (*lead, D) and rel(mixed, want) < TOL[dtype], rel(mixed, want))

        hyper = mx.array(rng.randn(*lead, HC * D).astype(np.float32)).astype(dtype)
        x = mx.array(rng.randn(*lead, D).astype(np.float32)).astype(dtype)
        out = qs.inject_streams(hyper, x, gate)
        want = f64(hyper) + (f64(x)[..., None, :] * f64(gate)[..., None]).reshape(*lead, HC * D)
        check(f"inject_streams {dtype} rows {lead}", out.shape == hyper.shape and rel(out, want) < TOL[dtype], rel(out, want))


def build(dtype):
    mx.random.seed(0)
    model = Model(ModelArgs.from_dict(CFG))
    params = [(k, (mx.random.normal(v.shape) * 0.05).astype(dtype)) for k, v in tree_flatten(model.parameters())]
    model.load_weights(params)
    mx.eval(model.parameters())
    return model


def cache_arrays(cache):
    out = []

    def collect(v):
        if isinstance(v, mx.array):
            out.append(v)
        elif isinstance(v, (list, tuple)):
            for item in v:
                collect(item)

    for entry in cache:
        try:
            collect(entry.state)
        except Exception:  # noqa: BLE001
            pass
    return out


def run(model, steps=3):
    cache = model.make_cache()
    prompt = mx.array([[(13 * i + 7) % 480 + 1 for i in range(37)]])
    outs = [model(prompt, cache=cache)]
    for t in range(steps):
        outs.append(model(mx.array([[101 + t]]), cache=cache))
    mx.eval(outs, cache_arrays(cache))
    return outs, cache_arrays(cache)


print("2. swap")
for dtype in (mx.float32, mx.bfloat16):
    model = build(dtype)
    stock_out, stock_state = run(model)
    residuals, layers = qs.patch_qwen4_step(model)
    check(f"{dtype}: every gated residual with inject gates and every layer is swapped",
          (residuals, layers) == (2 * len(model.layers), len(model.layers)), (residuals, layers))
    fused_out, fused_state = run(model)
    worst = max(rel(a, f64(b)) for a, b in zip(fused_out, stock_out))
    check(f"{dtype}: prompt and decode logits match the stock forward", worst < (2e-4 if dtype == mx.float32 else 0.08), worst)
    same_shapes = len(fused_state) == len(stock_state) and all(a.shape == b.shape for a, b in zip(fused_state, stock_state))
    worst_state = max(rel(a, f64(b)) for a, b in zip(fused_state, stock_state)) if same_shapes else float("inf")
    check(f"{dtype}: caches match the stock forward's", same_shapes and worst_state < (2e-4 if dtype == mx.float32 else 0.08), worst_state)
    if dtype == mx.float32:
        arg = [int(mx.argmax(o[0, -1]).item()) for o in fused_out] == [int(mx.argmax(o[0, -1]).item()) for o in stock_out]
        check("float32: the same greedy token at every step", arg)

print("3. scope")
model = build(mx.float32)
first = qs.patch_qwen4_step(model)
check("idempotent", qs.patch_qwen4_step(model) == first, first)
check("the final mixer keeps mlx-lm's class", type(model.model.hyper_connection_mixer).__name__ == "GatedResidual")
other = nn.Linear(4, 4)
holder = nn.Module()
holder.inner = other
check("a model that is not Qwen4 is left alone", qs.patch_qwen4_step(holder) == (0, 0) and type(other) is nn.Linear)
model = build(mx.float32)
real = dict(qs._STOCK_CALL_SHA)
try:
    qs._STOCK_CALL_SHA["DecoderLayer"] = frozenset({"0" * 64})
    residuals, layers = qs.patch_qwen4_step(model)
    check("a changed DecoderLayer forward is not swapped, the residuals still are",
          layers == 0 and residuals == 2 * len(model.layers) and type(model.layers[0]).__name__ == "DecoderLayer", (residuals, layers))
finally:
    qs._STOCK_CALL_SHA.update(real)
train = build(mx.float32)
qs.patch_qwen4_step(train)
ref = build(mx.float32)
h = mx.random.normal((1, 3, 4 * 64))
train.train()
ref.train()
a, b = train.layers[0].attn_hyper_connection(h), ref.layers[0].attn_hyper_connection(h)
check("training keeps the stock residual", bool(mx.array_equal(a[0], b[0])) and bool(mx.array_equal(a[1], b[1])))

print("4. fused router on Qwen4's MoE block")
model = build(mx.float32)
block = model.layers[0].mlp
x = mx.random.normal((2, 5, 64))
want = block(x)
n = fr.patch_moe_blocks_with_fused_router(model)
check("every MoE block is swapped", n == len(model.layers), n)
got = model.layers[0].mlp(x)
check("the swapped block gives the stock output", rel(got, f64(want)) < 2e-5, rel(got, f64(want)))
check("the swap is idempotent", fr.patch_moe_blocks_with_fused_router(model) == n)
one = mx.random.normal((1, 1, 64))
stock_block = build(mx.float32).layers[0].mlp
check("one decode row matches as well", rel(model.layers[0].mlp(one), f64(stock_block(one))) < 2e-5)

print("5. same-input linears as one quantized matmul")


def build_quantized():
    model = build(mx.float32)
    # 4-bit, group 32 (MLX's smallest), for every linear whose input is a multiple of it. The router
    # stays float, as in the checkpoint.
    nn.quantize(model, group_size=32, bits=4,
                class_predicate=lambda path, m: isinstance(m, nn.Linear) and not path.endswith("mlp.gate")
                and m.weight.shape[1] % 32 == 0)
    mx.eval(model.parameters())
    return model


def decode_run(model):
    cache = model.make_cache()
    prompt = mx.array([[(13 * i + 7) % 480 + 1 for i in range(21)]])
    outs = [model(prompt, cache=cache)]
    for t in range(3):
        outs.append(model(mx.array([[101 + t]]), cache=cache))
    mx.eval(outs, cache_arrays(cache))
    return outs, cache_arrays(cache)


stock = build_quantized()
stock_out, stock_state = decode_run(stock)
grouped = build_quantized()
n_sets = qs.patch_qwen4_linear_groups(grouped)
kinds = [layer.layer_type for layer in grouped.layers]
check("one set per GatedDeltaNet, attention and MoE block",
      n_sets == kinds.count("linear_attention") + kinds.count("full_attention") + len(kinds), (n_sets, kinds))
calls = []
real_fold = qs.fused_linears.fused_decode_linears


def counting(linears, x):
    out = real_fold(linears, x)
    calls.append((len(linears), x.shape[1], out is not None))
    return out


qs.fused_linears.fused_decode_linears = counting
try:
    got_out, got_state = decode_run(grouped)
finally:
    qs.fused_linears.fused_decode_linears = real_fold
check("logits are bit-identical to the separate calls, prompt and decode",
      all(bool(mx.array_equal(a, b)) for a, b in zip(got_out, stock_out)))
check("caches are bit-identical as well",
      len(got_state) == len(stock_state) and all(bool(mx.array_equal(a, b)) for a, b in zip(got_state, stock_state)))
decode_folds = [c for c in calls if c[1] == 1]
check("every set folds once per decode step", len(decode_folds) == 3 * n_sets and all(c[2] for c in decode_folds),
      (len(decode_folds), n_sets))
check("a prompt of several rows keeps the separate calls", all(not c[2] for c in calls if c[1] != 1))
check("idempotent", qs.patch_qwen4_linear_groups(grouped) == n_sets)
lin = grouped.layers[0].linear_attn.in_proj_z
a1, a2 = mx.random.normal((1, 1, 64)), mx.random.normal((1, 1, 64))
ref_layer = stock.layers[0].linear_attn.in_proj_z
check("a member handed another input answers for that input",
      bool(mx.array_equal(lin(a1), ref_layer(a1))) and bool(mx.array_equal(lin(a2), ref_layer(a2))))
group = lin._sglang_group[0]
for member in group.linears:
    member(a1)
check("the set keeps nothing alive once every member has been read", group.x is None and group.outs is None)

everything = build_quantized()
fr.patch_moe_blocks_with_fused_router(everything)
qs.patch_qwen4_step(everything)
n_all = qs.patch_qwen4_linear_groups(everything)
check("the sets are found under the other folds' classes", n_all == n_sets, (n_all, n_sets))
all_out, _ = decode_run(everything)
worst = max(rel(a, f64(b)) for a, b in zip(all_out, stock_out))
check("all three folds together stay on the stock logits", worst < 2e-4, worst)

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    print("FAILED:", fails)
    sys.exit(1)
