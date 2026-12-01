#!/usr/bin/env python3
"""Unit test for causal query blocks (patch 073, issue #27). No server, no model.

  1. A causal prefill call past depth 0 is split into blocks and has the bits
     of MLX's single call; each block is handed only the keys through its
     last row.
  2. Calls it must leave alone go to the stock function untouched: depth 0,
     few rows, an array mask, no mask, extra keyword arguments.
  3. Installing twice wraps once; a block size of 0 installs nothing.

  python scripts/eval/test_causal_query_blocks_unit.py   (sglang-0523 env)
"""
import sys
import types

import mlx.core as mx

from sglang.srt.hardware_backend.mlx import causal_query_blocks as cqb

FAILS = []


def check(name, ok, detail=None):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + ("" if ok or detail is None else f"  {detail}"))
    if not ok:
        FAILS.append(name)


def make_module(calls):
    module = types.ModuleType("fake_attention")

    def scaled_dot_product_attention(queries, keys, values, cache, scale, mask, **kwargs):
        calls.append((queries.shape[2], keys.shape[2], mask if isinstance(mask, str) or mask is None else "array", kwargs))
        return mx.fast.scaled_dot_product_attention(queries, keys, values, scale=scale, mask=mask)

    module.scaled_dot_product_attention = scaled_dot_product_attention
    return module


def same_bits(a, b):
    return int(mx.sum(a.astype(mx.float32) != b.astype(mx.float32)).item()) == 0


def main():
    mx.random.seed(0)
    H, KV, D = 4, 2, 32
    calls = []
    module = make_module(calls)
    stock = module.scaled_dot_product_attention

    print("1. blocks")
    check("installs", cqb.install(module))
    for rows, depth in ((1024, 512), (1536, 2048), (1100, 37)):
        q = mx.random.normal((1, H, rows, D)).astype(mx.bfloat16)
        k = mx.random.normal((1, KV, depth + rows, D)).astype(mx.bfloat16)
        v = mx.random.normal((1, KV, depth + rows, D)).astype(mx.bfloat16)
        ref = mx.fast.scaled_dot_product_attention(q, k, v, scale=D**-0.5, mask="causal")
        calls.clear()
        out = module.scaled_dot_product_attention(q, k, v, None, D**-0.5, "causal")
        block = cqb.block_rows()
        want = [(min(block, rows - s), depth + min(s + block, rows)) for s in range(0, rows, block)]
        check(f"{rows} rows at depth {depth}: blocks read keys through their last row",
              [(c[0], c[1]) for c in calls] == want, calls)
        check(f"{rows} rows at depth {depth}: same bits as one call", out.shape == ref.shape and same_bits(out, ref))

    print("2. left alone")
    q = mx.random.normal((1, H, 1024, D)).astype(mx.bfloat16)
    k = mx.random.normal((1, KV, 1024, D)).astype(mx.bfloat16)
    deep = mx.random.normal((1, KV, 2048, D)).astype(mx.bfloat16)
    array_mask = mx.zeros((1024, 2048), dtype=mx.bfloat16)
    cases = {
        "depth 0": (q, k, k, "causal", {}),
        "few rows": (q[:, :, :512], deep[:, :, :1536], deep[:, :, :1536], "causal", {}),
        "an array mask": (q, deep, deep, array_mask, {}),
        "no mask": (q, deep, deep, None, {}),
    }
    for name, (qq, kk, vv, mask, kw) in cases.items():
        calls.clear()
        module.scaled_dot_product_attention(qq, kk, vv, None, D**-0.5, mask, **kw)
        check(f"{name}: one stock call", len(calls) == 1 and calls[0][0] == qq.shape[2], calls)
    calls.clear()
    try:
        module.scaled_dot_product_attention(q, deep, deep, None, D**-0.5, "causal", sinks=None)
    except TypeError:
        pass
    check("extra keyword arguments: one stock call", len(calls) == 1 and calls[0][3] == {"sinks": None}, calls)

    print("3. install")
    check("a second install does nothing", not cqb.install(module))
    cqb.block_rows.cache_clear()
    import os

    os.environ["SGLANG_MLX_CAUSAL_QUERY_BLOCKS"] = "0"
    fresh = make_module([])
    check("block size 0 installs nothing", not cqb.install(fresh) and not hasattr(fresh.scaled_dot_product_attention, "_sglang_query_blocks"))
    os.environ.pop("SGLANG_MLX_CAUSAL_QUERY_BLOCKS")
    cqb.block_rows.cache_clear()
    del stock

    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
