#!/usr/bin/env python3
"""Unit test for the Inkling 2 verify-shape expert kernel (patch 047). Metal, no server.

Needs the `inkling2` env and the cached mlx-community/Inkling-2-Mini-4bit
checkpoint (skips otherwise): the kernel must reproduce gather_qmm on the real
NVFP4 expert stacks bit for bit.

  1. Install: every NVFP4 stack is patched, the MXFP8 stacks (layers 20-23) are not.
  2. Bits: blocks of 2, 3, 4, 8 and 16 rows, with repeated experts across rows,
     equal the stock Experts call exactly; one row and a block past MAX_ROWS take
     the stock call.

  python scripts/eval/test_inkling2_verify_experts_unit.py
"""
import glob
import os
import sys

import mlx.core as mx

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


snaps = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/*/config.json"))
try:
    from mlx_lm import load
    from mlx_lm.models import inkling2  # noqa: F401
except ImportError:
    snaps = []
if not snaps:
    print("SKIP: needs the inkling2 env and the cached mlx-community/Inkling-2-Mini-4bit")
    sys.exit(0)

from sglang.srt.hardware_backend.mlx.moe import inkling2_verify_experts as ve  # noqa: E402

model, _ = load(os.path.dirname(snaps[0]))
stacks = [(name, m) for name, m in model.named_modules() if type(m).__name__ == "Experts"]
stock = {name: type(m) for name, m in stacks}
nvfp4 = [name for name, m in stacks if ve.supported(m.gate_up_proj, mx.bfloat16)]

print("1. install")
patched = ve.patch_inkling2_experts(model)
check("every NVFP4 stack is patched", patched == len(nvfp4) and patched > 0, (patched, len(nvfp4)))
check("the MXFP8 stacks keep the stock call",
      all(not getattr(type(m), "_sglang_verify_experts", False) for name, m in stacks if name not in nvfp4))

print("2. bits")
mx.random.seed(0)
for name in (nvfp4[0], nvfp4[len(nvfp4) // 2], nvfp4[-1]):
    module = dict(stacks)[name]
    for rows in (1, 2, 3, 4, 8, 16, 17):
        x = (mx.random.normal((1, rows, module.gate_up_proj.weight.shape[-1] * 8)) * 0.5).astype(mx.bfloat16)
        # Rows draw from a small expert range so blocks repeat experts, as consecutive tokens do.
        idx = mx.stack([mx.random.permutation(24)[:8] for _ in range(rows)])[None].astype(mx.int32)
        got = module(x, idx)
        ref = stock[name].__call__(module, x, idx)
        mx.eval(got, ref)
        exact = bool(mx.array_equal(got, ref).item())
        tag = "kernel" if ve.MIN_ROWS <= rows <= ve.MAX_ROWS else "stock call"
        check(f"{name.split('.')[-3] if '.' in name else name} {rows} rows ({tag}) equals gather_qmm",
              exact and got.shape == ref.shape, float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32)))))

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
