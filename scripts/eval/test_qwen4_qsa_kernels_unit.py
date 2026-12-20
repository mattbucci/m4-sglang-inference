#!/usr/bin/env python3
"""Unit test for patch 091 (Qwen4's sparse attention on a decode row in four kernels,
qwen4_qsa_kernels.py). Random weights at Qwen4's attention geometry (16 heads of 256, 2 kv heads,
an indexer of 4 heads of 128 with a 2,048-token budget and blocks of 4), no download, no server.

  1. Selection: from synthetic indexer caches of 2,049 to 65,536 tokens, with and without tied
     scores, the kernels give mlx-lm's positions and mask in the same order, bit for bit.
  2. Decode rows: after a stock prefill of 2,100, 3,000 and 9,000 tokens, decode steps through
     the swapped classes give the stock attention output bit for bit; the first one checks the
     in-place attention against MLX's SDPA and every later one reads the rows in place.
  3. Scope: under the budget, several rows, and a cache with left padding take mlx-lm's path;
     the swap is idempotent.

  python scripts/eval/test_qwen4_qsa_kernels_unit.py   (sglang-101-qwen4 env)
"""
import copy
import importlib.util
import math
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.qwen4_exp") is None:
    print("SKIP: this env's mlx-lm has no qwen4_exp (run in sglang-101-qwen4)")
    raise SystemExit(0)

from mlx_lm.models.cache import KVCache  # noqa: E402
from mlx_lm.models.qwen4_exp.layers import Attention  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen4_qsa_kernels as qk  # noqa: E402

fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    detail = "" if cond else str(detail)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")


ARGS = SimpleNamespace(
    num_attention_heads=16, num_key_value_heads=2, head_dim=256, hidden_size=1024, rms_norm_eps=1e-6,
    partial_rotary_factor=0.25, rope_theta=10_000_000.0, mrope_section=[11, 11, 10],
    indexer_n_heads=4, indexer_head_dim=128, indexer_kv_heads=1, indexer_budget=2048,
    indexer_compress_ratio=4, sparse_attention=True, sparse_prefill_min_context=4096,
    sparse_prefill_fused=True,
)


def stock_select(q32, values, kv_len, r=4, k=512, d=128):
    """mlx-lm's decode-row selection (QSAIndexer.__call__, S == 1, no padding)."""
    n_blocks = kv_len // r
    block_keys = values[:, 0, r - 1 : n_blocks * r : r]
    scores = q32 @ block_keys[:, None].astype(mx.float32).swapaxes(-1, -2)
    scores = mx.maximum(scores, 0).sum(axis=1) / math.sqrt(d)
    top = mx.argpartition(-scores, k - 1, axis=-1)[..., :k]
    ids = mx.concatenate([top.astype(mx.int64), mx.full((1, 1, 1), n_blocks, mx.int64)], axis=-1)
    tok = (ids[..., None] * r + mx.arange(r)).reshape(1, 1, -1)
    valid = tok <= kv_len - 1
    return mx.minimum(tok, kv_len - 1), valid


print("1. selection")
idx = SimpleNamespace(compress_ratio=4, head_dim=128, block_topk=512, n_heads=4, token_budget=2048)
mx.random.seed(0)
for kv_len, ties in ((2049, False), (2051, False), (3001, False), (8190, True), (30391, False), (65536, False),
                     (65536, True)):
    alloc = ((kv_len + 255) // 256) * 256
    values = (mx.random.normal((1, 1, alloc, 128)) * 0.5).astype(mx.bfloat16)
    if ties:
        # Every eighth block repeats block 0's key: their scores tie exactly.
        rows = mx.arange(3, alloc, 32)
        values[:, :, rows] = values[:, :, 3:4]
    q32 = mx.random.normal((1, 4, 1, 128)).astype(mx.float32)
    want_tok, want_valid = stock_select(q32, values, kv_len)
    got_tok, got_valid = qk.select(idx, q32, values, kv_len)
    mx.eval(want_tok, want_valid, got_tok, got_valid)
    same = bool(mx.array_equal(got_tok.astype(mx.int64), want_tok)) and bool(mx.array_equal(got_valid, want_valid))
    check(f"{kv_len} tokens{' with ties' if ties else ''}: positions, order and mask", same,
          f"{int(mx.sum(got_tok.astype(mx.int64) != want_tok))} positions differ")


def build(seed):
    mx.random.seed(seed)
    m = Attention(ARGS)
    params = [(k, (mx.random.normal(v.shape) * 0.05).astype(mx.bfloat16)) for k, v in tree_flatten(m.parameters())]
    m.load_weights(params)
    for norm in (m.q_norm, m.k_norm, m.indexer.q_layernorm, m.indexer.k_layernorm):
        norm.weight = (1 + mx.random.normal(norm.weight.shape) * 0.1).astype(mx.bfloat16)
    m.eval()
    mx.eval(m.parameters())
    return m


def holder_of(m):
    h = nn.Module()
    h.layers = [m]
    return h


print("2. decode rows")
calls = {"select": 0, "gather": 0, "indexed_sdpa": 0}
_select, _gather, _indexed = qk.select, qk.gather, qk.indexed_sdpa


def counted_select(*a, **k):
    calls["select"] += 1
    return _select(*a, **k)


def counted_gather(*a, **k):
    calls["gather"] += 1
    return _gather(*a, **k)


def counted_indexed(*a, **k):
    calls["indexed_sdpa"] += 1
    return _indexed(*a, **k)


qk.select, qk.gather, qk.indexed_sdpa = counted_select, counted_gather, counted_indexed
for depth in (2100, 3000, 9000):
    stock = build(1)
    kern_holder = holder_of(copy.deepcopy(stock))
    check(f"{depth}: patch covers the attention layer", qk.patch_qwen4_qsa(kern_holder) == 1)
    kern = kern_holder.layers[0]
    ca, cb = [KVCache(), KVCache()], [KVCache(), KVCache()]
    for s0 in range(0, depth, 1024):
        xp = (mx.random.normal((1, min(1024, depth - s0), ARGS.hidden_size)) * 0.5).astype(mx.bfloat16)
        a = stock(xp, "causal", ca)
        b = kern(xp, "causal", cb)
        mx.eval(a, b)
    exact = True
    for step in range(6):
        x = (mx.random.normal((1, 1, ARGS.hidden_size)) * 0.5).astype(mx.bfloat16)
        want = stock(x, None, ca)
        got = kern(x, None, cb)
        mx.eval(want, got)
        exact = exact and bool(mx.array_equal(want, got))
    check(f"{depth}: six decode steps bit-identical to the stock attention", exact)
check("every decode step took the kernels (18 selections, 18 in-place attentions, one gather to check them)",
      calls == {"select": 18, "gather": 1, "indexed_sdpa": 18}, calls)
check("the in-place attention matched MLX's SDPA on its first row", qk._SDPA_STATE["verified"] is True)
check("no kernel failure turned the swap off", not type(kern.indexer)._sglang_qsa_disabled)

print("3. scope")
m = build(2)
h = holder_of(m)
check("patch swaps the attention layer", qk.patch_qwen4_qsa(h) == 1)
check("patch is idempotent", qk.patch_qwen4_qsa(h) == 1)
check("the indexer is swapped", type(m.indexer).__name__.startswith("Kernel"))
c = [KVCache(), KVCache()]
x = (mx.random.normal((1, 1000, ARGS.hidden_size)) * 0.5).astype(mx.bfloat16)
m(x, "causal", c)
check("under the budget the indexer selects nothing",
      m.indexer(mx.random.normal((1, 1, ARGS.hidden_size)).astype(mx.bfloat16), c[1]) is None)
check("several rows are not a decode row", not qk._decode_row(m.indexer, mx.zeros((1, 2, 8)), c[1], None))
padded = SimpleNamespace(offset=5, left_padding=mx.array([1]))
check("a padded cache is not a decode row", not qk._decode_row(m.indexer, mx.zeros((1, 1, 8)), padded, None))

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    raise SystemExit(1)
