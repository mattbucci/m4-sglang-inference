#!/usr/bin/env python3
"""Unit test for patch 088 (Qwen4's hyper-connection reads in two launches on decode rows,
qwen4_hc_kernels.py). Random weights, no download, no server.

  1. Module (rows up to 16, the server takes one): mlx-lm's GatedResidual, quantized (4-bit group 64, 8-bit group 32), against
     hc_read for 1, 2, 5 and 16 rows: the mix and the inject gates within bf16 rounding
     of the stock forward; with a write, the stream sum is bit-identical to mlx-lm's
     _inject and the mix stays within rounding of the stock forward on that sum; the
     final mixer (no inject gates) too.
  2. Scope: more than 16 rows, float32 activations, unquantized projections and a module
     in training return None (the caller takes the composed path); one launch is built
     per input shape. With VERIFY_ROWS (patch 094) a verify forward of up to
     VERIFY_MAX_ROWS rows takes the kernels, each row as it runs alone.
  3. Swap: a tiny 4-bit Qwen4 patched with hc_kernels keeps prefill bit-identical to the
     patch 086 path (prefill rows never reach the kernels), decodes within bf16 rounding
     of it, and patching again without hc_kernels restores the 086 logits bit for bit.

  python scripts/eval/test_qwen4_hc_kernels_unit.py   (sglang-101-qwen4 env)
"""
import copy
import os
import sys
from types import SimpleNamespace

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
from mlx_lm.models.qwen4_exp.layers import GatedResidual, _inject  # noqa: E402
from mlx_lm.models.qwen4_exp.model import Model  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen4_hc_kernels as hk  # noqa: E402
from sglang.srt.hardware_backend.mlx import qwen4_step as qs  # noqa: E402

fails = []
count = 0
# bf16 keeps 8 mantissa bits; the kernels and the stock chain round at different points.
TOL = 2**-5


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    detail = "" if cond else str(detail)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")


def rel(got, want):
    got = np.array(got.astype(mx.float32)).astype(np.float64)
    want = np.array(want.astype(mx.float32)).astype(np.float64)
    return float(np.abs(got - want).max() / max(1e-9, np.abs(want).max()))


def module(h, r, bits, group, use_combine=True):
    args = SimpleNamespace(hc_count=4, hidden_size=h, hc_lowrank=r, rms_norm_eps=1e-6)
    m = GatedResidual(args, use_combine=use_combine)
    params = [(k, (mx.random.normal(v.shape) * 0.05).astype(mx.bfloat16)) for k, v in tree_flatten(m.parameters())]
    m.load_weights(params)
    m.hc_norm.weight = (1 + mx.random.normal(m.hc_norm.weight.shape) * 0.1).astype(mx.bfloat16)
    nn.quantize(m, group_size=group, bits=bits)
    m.eval()
    mx.eval(m.parameters())
    return m


print("1. module")
# The server takes one row; the kernels are written for up to 16.
hk.MAX_ROWS = 16
mx.random.seed(0)
H, R = 256, 64
for bits, group in ((4, 64), (8, 32)):
    m = module(H, R, bits, group)
    for rows in (1, 2, 5, 16):
        hyper = mx.random.normal((1, rows, 4 * H)).astype(mx.bfloat16)
        want_mixed, want_inj = m(hyper)
        out = hk.hc_read(m, hyper)
        ok = out is not None and out[0].shape == (1, rows, H) and out[1].shape == (1, rows, 4)
        check(f"{bits}-bit g{group}, {rows} rows: mix and gates", ok and rel(out[0], want_mixed) < TOL
              and rel(out[1], want_inj) < TOL, out and (rel(out[0], want_mixed), rel(out[1], want_inj)))

        x = (mx.random.normal((1, rows, H)) * 0.5).astype(mx.bfloat16)
        gate = mx.random.uniform(shape=(1, rows, 4)).astype(mx.bfloat16) * 2
        after = _inject(hyper, x, gate)
        want_mixed, want_inj = m(after)
        out = hk.hc_read(m, hyper, write=(x, gate))
        ok = out is not None and len(out) == 3
        check(f"{bits}-bit g{group}, {rows} rows: write sum bit-identical to _inject",
              ok and bool(mx.array_equal(out[1], after)), out is None)
        check(f"{bits}-bit g{group}, {rows} rows: mix after the write", ok and rel(out[0], want_mixed) < TOL
              and rel(out[2], want_inj) < TOL, ok and (rel(out[0], want_mixed), rel(out[2], want_inj)))

mixer = module(H, R, 4, 64, use_combine=False)
hyper = mx.random.normal((1, 1, 4 * H)).astype(mx.bfloat16)
out = hk.hc_read(mixer, hyper)
check("final mixer (no inject gates)", out is not None and rel(out, mixer(hyper)) < TOL, out is not None and rel(out, mixer(hyper)))

print("2. scope")
m = module(H, R, 4, 64)
check("17 rows take the composed path", hk.hc_read(m, mx.random.normal((1, 17, 4 * H)).astype(mx.bfloat16)) is None)
check("float32 activations take the composed path", hk.hc_read(m, mx.random.normal((1, 1, 4 * H))) is None)
plain = GatedResidual(SimpleNamespace(hc_count=4, hidden_size=H, hc_lowrank=R, rms_norm_eps=1e-6))
plain.set_dtype(mx.bfloat16)
check("unquantized projections take the composed path",
      hk.hc_read(plain, mx.random.normal((1, 1, 4 * H)).astype(mx.bfloat16)) is None)
m.train()
check("a module in training takes the composed path",
      hk.hc_read(m, mx.random.normal((1, 1, 4 * H)).astype(mx.bfloat16)) is None)
m.eval()
m2 = module(H, R, 4, 64)
for _ in range(3):
    hk.hc_read(m2, mx.random.normal((1, 1, 4 * H)).astype(mx.bfloat16))
hk.hc_read(m2, mx.random.normal((1, 2, 4 * H)).astype(mx.bfloat16))
check("one launch per input shape", len(m2.__dict__["_sglang_hc_launches"]) == 2, m2.__dict__["_sglang_hc_launches"].keys())

hk.MAX_ROWS = 1
check("two rows take the composed path in the server", hk.hc_read(module(H, R, 4, 64), mx.random.normal((1, 2, 4 * H)).astype(mx.bfloat16)) is None)

from sglang.srt.hardware_backend.mlx.gqa_shared_attention import verify_rows  # noqa: E402

hk.VERIFY_ROWS = True  # SGLANG_MLX_QWEN4_VERIFY_KERNELS (patch 094), as the runner sets it
mv = module(H, R, 4, 64)
x4 = mx.random.normal((1, hk.VERIFY_MAX_ROWS, 4 * H)).astype(mx.bfloat16)
check("outside a verify forward, several rows take the composed path", hk.hc_read(mv, x4) is None)
with verify_rows():
    many = hk.hc_read(mv, x4)
    five = hk.hc_read(mv, mx.random.normal((1, hk.VERIFY_MAX_ROWS + 1, 4 * H)).astype(mx.bfloat16))
alone = [hk.hc_read(mv, x4[:, i : i + 1]) for i in range(hk.VERIFY_MAX_ROWS)]
check("a verify forward's rows take the kernels, each row as it runs alone bit for bit (patch 094)",
      many is not None and all(bool(mx.array_equal(many[j][:, i : i + 1], alone[i][j]))
                               for i in range(hk.VERIFY_MAX_ROWS) for j in range(2)))
check("more verify rows than VERIFY_MAX_ROWS take the composed path", five is None)
hk.VERIFY_ROWS = False

print("3. swap")
cfg = copy.deepcopy(CFG)
cfg["text_config"].update({"hidden_size": 128, "hc_lowrank": 64})
mx.random.seed(1)
model = Model(ModelArgs.from_dict(cfg))
params = [(k, (mx.random.normal(v.shape) * 0.05).astype(mx.bfloat16)) for k, v in tree_flatten(model.parameters())]
model.load_weights(params)
nn.quantize(model, group_size=64, bits=4, class_predicate=lambda p, mod: isinstance(mod, nn.Linear)
            and mod.weight.shape[-1] % 64 == 0)
mx.eval(model.parameters())


def run(steps=4):
    cache = model.make_cache()
    prompt = mx.array([[(13 * i + 7) % 480 + 1 for i in range(37)]])
    outs = [model(prompt, cache=cache)]
    for t in range(steps):
        outs.append(model(mx.array([[101 + t]]), cache=cache))
    mx.eval(outs)
    return outs


qs.patch_qwen4_step(model)
base = run()
counts = qs.patch_qwen4_step(model, hc_kernels=True)
check("hc_kernels swaps every residual and layer", counts == (8, 4), counts)
got = run()
check("prefill bit-identical to the 086 path", bool(mx.array_equal(got[0], base[0])))
worst = max(rel(g, b) for g, b in zip(got[1:], base[1:]))
check("decode within rounding of the 086 path", worst < 0.05, worst)
launches = sum(len(mod.__dict__.get("_sglang_hc_launches", {})) for _, mod in model.named_modules())
check("decode rows went through the kernels", launches > 0, launches)
qs.patch_qwen4_step(model)
again = run()
check("patching without hc_kernels restores the 086 logits",
      all(bool(mx.array_equal(a, b)) for a, b in zip(again, base)))

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    raise SystemExit(1)
