#!/usr/bin/env python3
"""Kernel test for patch 069: grouped-query decode attention that loads each
key once for two query heads (gqa_shared_attention.py). Needs the Metal GPU.

  1. One row and several rows, at Gemma 4's full-attention shapes (32 query
     heads on 4 KV heads and 16 on 2, width 512): the output has the bits of
     MLX's kernel run row by row over each row's own keys.
  2. Shapes it must leave to MLX return None: narrow heads, 2-way groups,
     few keys, float32, a batch of two, too many rows.
  3. ``install`` routes a module's attention call through the kernel only
     while ``verify_rows()`` is open and the cache is of the given type.

  python scripts/eval/test_gqa_shared_attention_unit.py   (sglang-0523 env)
"""
import sys
import types

import mlx.core as mx

from sglang.srt.hardware_backend.mlx import gqa_shared_attention as ga

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def tensors(hq, hk, d, s, rows, dtype=mx.bfloat16, batch=1):
    q = mx.random.normal((batch, hq, rows, d)).astype(dtype)
    k = mx.random.normal((batch, hk, s, d)).astype(dtype)
    v = mx.random.normal((batch, hk, s, d)).astype(dtype)
    return q, k, v


def row_by_row(q, k, v, scale):
    s, rows = k.shape[2], q.shape[2]
    outs = []
    for r in range(rows):
        n = s - rows + 1 + r
        outs.append(mx.fast.scaled_dot_product_attention(
            q[:, :, r : r + 1], k[:, :, :n], v[:, :, :n], scale=scale, mask=None))
    return mx.concatenate(outs, axis=2)


def main():
    if mx.default_device() != mx.gpu:
        print("SKIP: no Metal GPU")
        return
    mx.random.seed(0)

    print("1. bits of MLX's kernel")
    for hq, hk, d, s, rows in ((32, 4, 512, 1100, 1), (32, 4, 512, 6000, 1), (32, 4, 512, 20000, 1),
                               (32, 4, 512, 6000, 3), (32, 4, 512, 20000, 5), (16, 2, 512, 9000, 2),
                               (32, 4, 512, 4099, 9)):
        q, k, v = tensors(hq, hk, d, s, rows)
        scale = d ** -0.5
        out = ga.shared_rows_attention(q, k, v, scale=scale)
        ref = row_by_row(q, k, v, scale)
        check(f"{hq} heads on {hk}, width {d}, {s} keys, {rows} rows: taken and bit-equal",
              out is not None and out.shape == ref.shape and bool(mx.array_equal(out, ref)),
              None if out is None else float(mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)))))

    print("2. left to MLX")
    for name, args, kw in (
        ("heads of width 256", (16, 2, 256, 9000, 1), {}),
        ("a 2-way group", (32, 16, 512, 9000, 1), {}),
        ("fewer than 1,024 keys", (32, 4, 512, 800, 1), {}),
        ("float32", (32, 4, 512, 9000, 1), {"dtype": mx.float32}),
        ("a batch of two", (32, 4, 512, 9000, 1), {"batch": 2}),
        ("more rows than the kernel carries", (32, 4, 512, 9000, 13), {}),
    ):
        q, k, v = tensors(*args, **kw)
        check(f"{name}: not taken", ga.shared_rows_attention(q, k, v, scale=1.0) is None)

    print("3. install")
    calls = []

    def stock(queries, keys, values, cache, scale, mask, **kwargs):
        calls.append(queries.shape[2])
        return "stock"

    class Full:
        pass

    class Window:
        pass

    module = types.SimpleNamespace(scaled_dot_product_attention=stock)
    check("installed once", ga.install(module, Full) and not ga.install(module, Full))
    q, k, v = tensors(32, 4, 512, 6000, 3)
    sdpa = module.scaled_dot_product_attention
    check("outside verify_rows the stock call runs", sdpa(q, k, v, Full(), 1.0, None) == "stock")
    with ga.verify_rows():
        out = sdpa(q, k, v, Full(), 512 ** -0.5, None)
        check("inside it, rows on a full cache take the kernel",
              not isinstance(out, str) and bool(mx.array_equal(out, row_by_row(q, k, v, 512 ** -0.5))))
        check("a windowed cache keeps the stock call", sdpa(q, k, v, Window(), 1.0, None) == "stock")
        check("one row keeps the stock call", sdpa(q[:, :, :1], k, v, Full(), 1.0, None) == "stock")
    check("closed again afterwards", sdpa(q, k, v, Full(), 1.0, None) == "stock")

    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
