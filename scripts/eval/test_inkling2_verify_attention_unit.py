#!/usr/bin/env python3
"""Unit test for the Inkling 2 split-KV verify attention (patch 047). Metal, no server.

Needs the `inkling2` env (mlx-lm with ml-explore/mlx-lm#2086). Random tensors at
Inkling's shapes (24 query heads, 8 KV heads, head 128, relative extent 1024).

  1. Full-attention visits: 2 to 16 query rows over 4K and 33K keys match mlx-lm's
     float32 reference as closely as its own relative_attention kernel does.
  2. Sliding visits (window 1024, keys = the window plus the new rows) likewise.
  3. Shapes below MLX's two-pass threshold, a batch of two or one row are declined
     (None), so the caller keeps its own kernel.

  python scripts/eval/test_inkling2_verify_attention_unit.py
"""
import sys

import mlx.core as mx

try:
    from mlx_lm.models.inkling2 import layers
    from mlx_lm.models.inkling2.kernels import relative_attention
except ImportError:
    print("SKIP: needs the inkling2 env")
    sys.exit(0)

from sglang.srt.hardware_backend.mlx.inkling2_verify_attention import rows_attention  # noqa: E402

fails, count = [], 0
HQ, HKV, D, R = 24, 8, 128, 1024
SCALE = D**-0.5


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def case(keys, rows, window):
    mx.random.seed(keys + rows)
    q = (mx.random.normal((1, HQ, rows, D)) * 0.5).astype(mx.bfloat16)
    k = (mx.random.normal((1, HKV, keys, D)) * 0.5).astype(mx.bfloat16)
    v = mx.random.normal((1, HKV, keys, D)).astype(mx.bfloat16)
    rel = (mx.random.normal((1, rows, HQ, R)) * 0.3).astype(mx.bfloat16)
    sinks = mx.random.normal((1, rows, HQ)).astype(mx.bfloat16)
    end = keys if not window else keys + 5000  # a rotating window keeps only its tail
    ref = layers._attention_reference(
        q, k, v, rel, sinks, scale=SCALE, window=window,
        query_positions=layers._positions(end - rows, rows),
        key_positions=mx.arange(keys) + (end - keys),
    )
    stock = relative_attention(q, k, v, rel, sinks, scale=SCALE, window=window,
                               key_start=mx.broadcast_to(keys - end, (1,)))
    got = rows_attention(q, k, v, rel, sinks, scale=SCALE, window=window)
    if got is None:
        return None, None
    got = got.transpose(0, 2, 1, 3)
    err = lambda a: float(mx.max(mx.abs(a.astype(mx.float32) - ref.astype(mx.float32))))
    return err(got), err(stock)


print("1. full-attention visits")
for keys in (4096, 33000):
    for rows in (2, 4, 8, 16):
        e_got, e_stock = case(keys, rows, 0)
        check(f"{rows} rows over {keys} keys", e_got is not None and e_got <= max(2 * e_stock, 2e-2),
              (e_got, e_stock))

print("2. sliding visits")
for rows in (2, 4, 8):
    e_got, e_stock = case(1023 + rows, rows, 1024)
    check(f"{rows} rows over a 1024 window", e_got is not None and e_got <= max(2 * e_stock, 2e-2), (e_got, e_stock))

print("3. declined shapes")
q = mx.zeros((1, HQ, 4, D), dtype=mx.bfloat16)
small = mx.zeros((1, HKV, 512, D), dtype=mx.bfloat16)
check("keys below the two-pass threshold", rows_attention(q, small, small, mx.zeros((1, 4, HQ, R), mx.bfloat16),
                                                           mx.zeros((1, 4, HQ), mx.bfloat16), scale=SCALE, window=0) is None)
one = mx.zeros((1, HQ, 1, D), dtype=mx.bfloat16)
big = mx.zeros((1, HKV, 4096, D), dtype=mx.bfloat16)
check("one row", rows_attention(one, big, big, mx.zeros((1, 1, HQ, R), mx.bfloat16),
                                mx.zeros((1, 1, HQ), mx.bfloat16), scale=SCALE, window=0) is None)

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
