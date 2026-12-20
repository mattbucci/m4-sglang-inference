#!/usr/bin/env python3
"""Unit test for patch 089 (Qwen4's GatedDeltaNet on a decode row in one kernel,
qwen4_gdn_kernels.py). Random weights at Qwen4's head geometry (key and value heads of
128, two value heads a key head, a conv of four), no download, no server.

  1. Decode rows: after a stock prefill, eight one-token steps through the kernel give
     the stock forward's output, conv window and recurrent state bit for bit, in bf16,
     with plain and 4-bit input projections.
  2. Verify rows (patch 094): two to MAX_ROWS rows through the several-row kernel give
     each row's output, the conv window and the state of as many one-row steps bit for
     bit, and gdn_cut gives the caches after any number of kept rows.
  3. Scope: a prefill (several rows), a masked call, a batch of two and a first step
     with no state take the stock forward; one launch is built per dtype.
  4. Swap: patch_qwen4_gdn swaps the module, is idempotent, leaves the stock call
     reachable for prefill, and runs a verify forward's rows through the kernels.

  python scripts/eval/test_qwen4_gdn_kernels_unit.py   (sglang-100-qwen4 env)
"""
import copy
import importlib.util
import sys
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.qwen4_exp") is None:
    print("SKIP: this env's mlx-lm has no qwen4_exp (run in sglang-100-qwen4)")
    raise SystemExit(0)

from mlx_lm.models.cache import ArraysCache  # noqa: E402
from mlx_lm.models.qwen4_exp.layers import GatedDeltaNet  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen4_gdn_kernels as gk  # noqa: E402

fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    detail = "" if cond else str(detail)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")


ARGS = SimpleNamespace(linear_num_value_heads=4, linear_num_key_heads=2, linear_key_head_dim=128,
                       linear_value_head_dim=128, linear_conv_kernel_dim=4, hidden_size=256,
                       output_gate_type="sigmoid", rms_norm_eps=1e-6)


def build(seed, quantize):
    mx.random.seed(seed)
    m = GatedDeltaNet(ARGS)
    params = [(k, (mx.random.normal(v.shape) * 0.08).astype(mx.bfloat16)) for k, v in tree_flatten(m.parameters())]
    m.load_weights(params)
    m.A_log = (mx.random.uniform(shape=m.A_log.shape) * 2 - 1).astype(mx.bfloat16)
    m.dt_bias = mx.random.normal(m.dt_bias.shape).astype(mx.bfloat16)
    m.norm.weight = (1 + mx.random.normal(m.norm.weight.shape) * 0.1).astype(mx.bfloat16)
    if quantize:
        nn.quantize(m, group_size=64, bits=4, class_predicate=lambda p, mod: isinstance(mod, nn.Linear))
    m.eval()
    mx.eval(m.parameters())
    return m


def max_diff(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


print("1. decode rows")
for quantize in (False, True):
    m = build(0, quantize)
    stock_cache = ArraysCache(2)
    x = (mx.random.normal((1, 9, 256)) * 0.5).astype(mx.bfloat16)
    m(x, None, stock_cache)
    kern_cache = ArraysCache(2)
    kern_cache[0], kern_cache[1] = stock_cache[0], stock_cache[1]
    exact = True
    worst = 0.0
    for step in range(8):
        tok = (mx.random.normal((1, 1, 256)) * 0.5).astype(mx.bfloat16)
        want = m(tok, None, stock_cache)
        got = gk.gdn_decode(m, tok, kern_cache)
        if got is None:
            exact = False
            worst = float("inf")
            break
        mx.eval(want, got, stock_cache[0], stock_cache[1], kern_cache[0], kern_cache[1])
        same = (bool(mx.array_equal(got, want)) and bool(mx.array_equal(kern_cache[0], stock_cache[0]))
                and bool(mx.array_equal(kern_cache[1], stock_cache[1])))
        exact = exact and same
        worst = max(worst, max_diff(got, want), max_diff(kern_cache[1], stock_cache[1]))
    label = "4-bit" if quantize else "plain"
    check(f"{label} projections: eight steps bit-identical (output, conv window, state)", exact, f"max diff {worst}")

print("2. verify rows (patch 094)")
for quantize in (False, True):
    m = build(4, quantize)
    start = ArraysCache(2)
    m((mx.random.normal((1, 9, 256)) * 0.5).astype(mx.bfloat16), None, start)
    label = "4-bit" if quantize else "plain"
    for rows in (2, 3, 4, gk.MAX_ROWS):
        xs = (mx.random.normal((1, rows, 256)) * 0.5).astype(mx.bfloat16)
        many = ArraysCache(2)
        many[0], many[1] = start[0], start[1]
        got, record = gk.gdn_rows(m, xs, many)
        one = ArraysCache(2)
        one[0], one[1] = start[0], start[1]
        after = []
        outs = []
        for i in range(rows):
            outs.append(gk.gdn_decode(m, xs[:, i : i + 1], one))
            after.append((one[0], one[1]))
        alone = mx.concatenate(outs, axis=1)
        mx.eval(got, alone, many[0], many[1], one[0], one[1])
        check(f"{label}, {rows} rows: each output row, the conv window and the state are one-row steps' bit for bit",
              bool(mx.array_equal(got, alone)) and bool(mx.array_equal(many[0], one[0]))
              and bool(mx.array_equal(many[1], one[1])), f"max diff {max_diff(got, alone)}")
        cuts_ok = True
        for kept in range(rows):
            conv, state = gk.gdn_cut(record, kept)
            want_conv, want_state = (start[0], start[1]) if kept == 0 else after[kept - 1]
            cuts_ok = cuts_ok and bool(mx.array_equal(conv, want_conv)) and bool(mx.array_equal(state, want_state))
        check(f"{label}, {rows} rows: cut after each kept row gives that many one-row steps' caches", cuts_ok)
    stock = ArraysCache(2)
    stock[0], stock[1] = start[0], start[1]
    xs = (mx.random.normal((1, 4, 256)) * 0.5).astype(mx.bfloat16)
    want = m(xs, None, stock)
    k4 = ArraysCache(2)
    k4[0], k4[1] = start[0], start[1]
    got, _ = gk.gdn_rows(m, xs, k4)
    rel = max_diff(got, want) / max(float(mx.max(mx.abs(want.astype(mx.float32)))), 1e-6)
    check(f"{label}: four kernel rows stay within 2 % of the stock four-row forward", rel < 0.02, rel)
too_many = ArraysCache(2)
too_many[0], too_many[1] = start[0], start[1]
check("more rows than MAX_ROWS take the stock forward",
      gk.gdn_rows(m, mx.random.normal((1, gk.MAX_ROWS + 1, 256)).astype(mx.bfloat16), too_many) is None)

print("3. scope")
m = build(1, False)
cache = ArraysCache(2)
m(mx.random.normal((1, 5, 256)).astype(mx.bfloat16), None, cache)
check("several rows take the stock forward", gk.gdn_decode(m, mx.random.normal((1, 3, 256)).astype(mx.bfloat16), cache) is None)
check("a batch of two takes the stock forward", gk.gdn_decode(m, mx.random.normal((2, 1, 256)).astype(mx.bfloat16), cache) is None)
check("a first step with no state takes the stock forward",
      gk.gdn_decode(m, mx.random.normal((1, 1, 256)).astype(mx.bfloat16), ArraysCache(2)) is None)
gk.gdn_decode(m, mx.random.normal((1, 1, 256)).astype(mx.bfloat16), cache)
gk.gdn_decode(m, mx.random.normal((1, 1, 256)).astype(mx.bfloat16), cache)
check("one launch per dtype", len(m.__dict__["_sglang_gdn_launches"]) == 1, m.__dict__["_sglang_gdn_launches"])

print("4. swap")
holder = nn.Module()
holder.layers = [build(2, False), build(3, False)]
ref = copy.deepcopy(holder.layers[0])
n = gk.patch_qwen4_gdn(holder)
check("patch swaps every GatedDeltaNet", n == 2, n)
check("patch is idempotent", gk.patch_qwen4_gdn(holder) == 2)
c1, c2 = ArraysCache(2), ArraysCache(2)
x = mx.random.normal((1, 6, 256)).astype(mx.bfloat16)
check("prefill through the swapped class is the stock forward",
      bool(mx.array_equal(holder.layers[0](x, None, c1), ref(x, None, c2))))
tok = mx.random.normal((1, 1, 256)).astype(mx.bfloat16)
check("decode through the swapped class matches the stock forward",
      bool(mx.array_equal(holder.layers[0](tok, None, c1), ref(tok, None, c2))))
masked = holder.layers[0](tok, mx.array([[True]]), c1)
check("a masked call runs (stock forward)", masked.shape == (1, 1, 256))
from sglang.srt.hardware_backend.mlx.gqa_shared_attention import verify_rows  # noqa: E402

c3 = ArraysCache(2)
c3[0], c3[1] = c1[0], c1[1]
xs = mx.random.normal((1, 3, 256)).astype(mx.bfloat16)
cs, cr = ArraysCache(2), ArraysCache(2)
cs[0], cs[1] = cr[0], cr[1] = c1[0], c1[1]
with verify_rows():
    stock_rows = holder.layers[0](xs, None, cs)
check("without SGLANG_MLX_QWEN4_VERIFY_KERNELS a verify forward's rows keep the stock forward",
      bool(mx.array_equal(stock_rows, ref(xs, None, cr))))
gk.VERIFY_ROWS = True  # SGLANG_MLX_QWEN4_VERIFY_KERNELS, as the runner sets it
with verify_rows():
    rows_out = holder.layers[0](xs, None, c1)
steps = mx.concatenate([gk.gdn_decode(holder.layers[0], xs[:, i : i + 1], c3) for i in range(3)], axis=1)
check("a verify forward's rows through the swapped class run the kernels",
      bool(mx.array_equal(rows_out, steps)) and bool(mx.array_equal(c1[1], c3[1])))

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    raise SystemExit(1)
