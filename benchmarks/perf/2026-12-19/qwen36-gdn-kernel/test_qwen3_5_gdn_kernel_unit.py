#!/usr/bin/env python3
"""Unit test for patch 096 (Qwen3.5 / 3.6's GatedDeltaNet on a decode row in one kernel,
qwen3_5_gdn_kernel.py, behind patch 031's swap). Random weights at Qwen3.6's head geometry (key
and value heads of 128, two value heads a key head, a conv of four), no download, no server.

  1. Decode rows: eight chained decode steps through the kernel give patch 031's path bit for
     bit (output, conv window, recurrent state), in bf16, with plain and 4-bit projections, for
     one row and for a batch of three.
  2. Scope: with the flag off the swap runs 031's path; heads other than 128 keep 031's path
     with the flag on; a prefill keeps the stock chain.

  python scripts/eval/test_qwen3_5_gdn_kernel_unit.py   (sglang-100 env)
"""
import os
import types

os.environ.setdefault("SGLANG_USE_MLX", "1")

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx_lm.models.cache import ArraysCache  # noqa: E402
from mlx_vlm.models.qwen3_5 import language as lang  # noqa: E402

from sglang.srt.hardware_backend.mlx import gated_delta_front as gf  # noqa: E402
from sglang.srt.hardware_backend.mlx import qwen3_5_gdn_kernel as gk  # noqa: E402

FAILS = []
COUNT = [0]


def check(name, ok, detail=""):
    COUNT[0] += 1
    print(("  [PASS] " if ok else "  [FAIL] ") + name + ("" if ok or not detail else f" -- {detail}"))
    if not ok:
        FAILS.append(name)


def make_block(seed=3, head=128, quantize=False, kh=2, vh=4, hidden=256):
    cfg = types.SimpleNamespace(
        hidden_size=hidden, linear_num_value_heads=vh, linear_num_key_heads=kh,
        linear_key_head_dim=head, linear_value_head_dim=head, linear_conv_kernel_dim=4, rms_norm_eps=1e-6,
    )
    mx.random.seed(seed)
    b = lang.Qwen3_5GatedDeltaNet(cfg)
    for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"):
        lin = getattr(b, name)
        lin.weight = mx.random.normal(lin.weight.shape) * 0.06
    b.conv1d.weight = mx.random.normal(b.conv1d.weight.shape) * 0.5
    b.A_log = mx.log(mx.random.uniform(0.1, 16, (vh,)))
    b.dt_bias = mx.random.normal((vh,))
    b.norm.weight = 1 + 0.2 * mx.random.normal((head,))
    b.set_dtype(mx.bfloat16)
    if quantize:
        nn.quantize(b, group_size=64, bits=4, class_predicate=lambda p, m: isinstance(m, nn.Linear))
    b.eval()
    mx.eval(b.parameters())
    holder = nn.Module()
    holder.layers = [b]
    gf.patch_gated_delta_front(holder)
    return b


def primed(b, rows, seed):
    mx.random.seed(seed)
    cache = ArraysCache(size=2)
    cache[0] = mx.random.normal((rows, b.conv_kernel_size - 1, b.conv_dim)).astype(mx.bfloat16)
    cache[1] = (mx.random.normal((rows, b.num_v_heads, b.head_v_dim, b.head_k_dim)) * 0.1).astype(mx.float32)
    mx.eval(cache[0], cache[1])
    return cache


def run(b, cache, xs, full):
    gf.FULL_KERNEL = full
    outs = []
    try:
        for x in xs:
            y = b(x, None, cache)
            mx.eval(y, cache[0], cache[1])
            outs.append(y)
    finally:
        gf.FULL_KERNEL = False
    return outs


def main():
    print("1. decode rows")
    calls = [0]
    real = gk.gdn_decode

    def counted(*a, **k):
        calls[0] += 1
        return real(*a, **k)

    gk.gdn_decode = counted
    for quantize in (False, True):
        for rows in (1, 3):
            b = make_block(quantize=quantize)
            mx.random.seed(11)
            xs = [(mx.random.normal((rows, 1, 256)) * 0.5).astype(mx.bfloat16) for _ in range(8)]
            want_cache, got_cache = primed(b, rows, 5), primed(b, rows, 5)
            want = run(b, want_cache, xs, False)
            before = calls[0]
            got = run(b, got_cache, xs, True)
            same = all(bool(mx.array_equal(g, w)) for g, w in zip(got, want))
            same_conv = bool(mx.array_equal(got_cache[0], want_cache[0]))
            same_state = bool(mx.array_equal(got_cache[1], want_cache[1]))
            worst = max(float(mx.abs(g.astype(mx.float32) - w.astype(mx.float32)).max()) for g, w in zip(got, want))
            label = f"{'4-bit' if quantize else 'plain'} projections, {rows} row{'s' if rows > 1 else ''}"
            check(f"{label}: eight steps bit-identical to 031's path (output, conv window, state)",
                  same and same_conv and same_state, f"max out diff {worst}, conv {same_conv}, state {same_state}")
            check(f"{label}: every step ran the kernel", calls[0] - before == 8, calls[0] - before)
    gk.gdn_decode = real

    print("2. scope")
    b = make_block()
    mx.random.seed(12)
    xs = [(mx.random.normal((1, 1, 256)) * 0.5).astype(mx.bfloat16) for _ in range(3)]
    ca, cb = primed(b, 1, 6), primed(b, 1, 6)
    a = run(b, ca, xs, False)
    gf.FULL_KERNEL = False
    b2 = b(xs[0], None, primed(b, 1, 6))
    check("with the flag off the swap runs 031's path", bool(mx.array_equal(b2, a[0])))
    small = make_block(head=32, kh=2, vh=4, hidden=96)
    check("heads of 32 are not the kernel's", not gk.eligible(small, mx.bfloat16))
    xs32 = [(mx.random.normal((1, 1, 96)) * 0.5).astype(mx.bfloat16) for _ in range(2)]
    w32 = run(small, primed(small, 1, 7), xs32, False)
    g32 = run(small, primed(small, 1, 7), xs32, True)
    check("heads of 32 keep 031's path with the flag on", all(bool(mx.array_equal(g, w)) for g, w in zip(g32, w32)))
    gf.FULL_KERNEL = True
    try:
        xp = (mx.random.normal((1, 5, 256)) * 0.5).astype(mx.bfloat16)
        cp1, cp2 = primed(b, 1, 8), primed(b, 1, 8)
        p1 = b(xp, None, cp1)
        p2 = lang.Qwen3_5GatedDeltaNet.__call__(b, xp, None, cp2)
        check("a prefill keeps the stock chain", bool(mx.array_equal(p1, p2)))
    finally:
        gf.FULL_KERNEL = False

    print(f"\n{COUNT[0] - len(FAILS)}/{COUNT[0]} checks passed")
    if FAILS:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
