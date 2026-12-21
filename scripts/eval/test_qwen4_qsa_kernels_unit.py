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
  4. Several rows (change 100, ``VERIFY_ROWS``): forwards of two to eight rows past the budget,
     kept or trimmed as a rejected draft is, give mlx-lm's selection at every position it keeps
     and its attention output bit for bit; rows that start under the budget or under
     ``VERIFY_MIN_KEYS``, more than ``MAX_ROWS`` rows and the flag off take mlx-lm's path.

  python scripts/eval/test_qwen4_qsa_kernels_unit.py   (sglang-101-qwen4 env)
"""
import copy
import math
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

import os  # noqa: E402
import sys  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_tiny_config import skip_without_qwen4  # noqa: E402

skip_without_qwen4()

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

print("4. several rows (change 100)")
qk.VERIFY_ROWS = True
min_keys, qk.VERIFY_MIN_KEYS = qk.VERIFY_MIN_KEYS, 0
for depth in (2100, 3001, 9000):
    stock = build(3)
    kern_holder = holder_of(copy.deepcopy(stock))
    qk.patch_qwen4_qsa(kern_holder)
    kern = kern_holder.layers[0]
    ca, cb = [KVCache(), KVCache()], [KVCache(), KVCache()]
    for s0 in range(0, depth, 1024):
        xp = (mx.random.normal((1, min(1024, depth - s0), ARGS.hidden_size)) * 0.5).astype(mx.bfloat16)
        mx.eval(stock(xp, "causal", ca), kern(xp, "causal", cb))
    before = calls["select"]
    exact = picks = True
    launched = 0
    # Rows cross block ends (blocks of four); some forwards are trimmed back to one kept row.
    for step, rows in enumerate((2, 3, 4, 2, 8, 3, 4, 4)):
        x = (mx.random.normal((1, rows, ARGS.hidden_size)) * 0.5).astype(mx.bfloat16)
        if step % 2 == 0:
            # The selection alone, on copies of the caches.
            ia, ib = copy.deepcopy(ca[1]), copy.deepcopy(cb[1])
            wt, wv = stock.indexer(x, ia)
            gt, gv = kern.indexer(x, ib)
            mx.eval(wt, wv, gt, gv)
            launched += rows
            picks = picks and bool(mx.array_equal(wv, gv)) and bool(
                mx.array_equal(mx.where(wv, wt, -1).astype(mx.int64), mx.where(gv, gt, -1).astype(mx.int64)))
        want = stock(x, "causal", ca)
        got = kern(x, "causal", cb)
        mx.eval(want, got)
        launched += rows
        exact = exact and bool(mx.array_equal(want, got))
        if step % 3 == 1:
            for c in ca + cb:
                c.trim(rows - 1)
    check(f"{depth}: mlx-lm's kept positions, order and mask for every row", picks)
    check(f"{depth}: eight several-row forwards bit-identical to the stock attention", exact)
    check(f"{depth}: every row selected through the kernels", calls["select"] - before == launched,
          (calls["select"] - before, launched))
    x1 = (mx.random.normal((1, 1, ARGS.hidden_size)) * 0.5).astype(mx.bfloat16)
    want, got = stock(x1, None, ca), kern(x1, None, cb)
    mx.eval(want, got)
    check(f"{depth}: a decode row after them is bit-identical", bool(mx.array_equal(want, got)))
check("no kernel failure turned the swap off", not type(kern.indexer)._sglang_qsa_disabled)
m = build(4)
qk.patch_qwen4_qsa(holder_of(m))
c = [KVCache(), KVCache()]
m(x := (mx.random.normal((1, 2046, ARGS.hidden_size)) * 0.5).astype(mx.bfloat16), "causal", c)
x3 = (mx.random.normal((1, 3, ARGS.hidden_size)) * 0.5).astype(mx.bfloat16)
check("rows that start under the budget take mlx-lm's path", not qk._verify_rows(m.indexer, x3, c[1], None))
m(x3, "causal", c)
check("past it they take the kernels", qk._verify_rows(m.indexer, x3, c[1], None))
x9 = mx.zeros((1, qk.MAX_ROWS + 1, ARGS.hidden_size), mx.bfloat16)
check("more than MAX_ROWS rows take mlx-lm's path", not qk._verify_rows(m.indexer, x9, c[1], None))
qk.VERIFY_MIN_KEYS = min_keys
check("under VERIFY_MIN_KEYS (32,768 keys) several rows take mlx-lm's path",
      min_keys == 32768 and not qk._verify_rows(m.indexer, x3, c[1], None))
c[1].offset = min_keys - 1
check("from VERIFY_MIN_KEYS they take the kernels", qk._verify_rows(m.indexer, x3, c[1], None))
c[1].offset = 2049
qk.VERIFY_MIN_KEYS = 0
qk.VERIFY_ROWS = False
check("with the flag off several rows take mlx-lm's path", not qk._verify_rows(m.indexer, x3, c[1], None))
stock = build(5)
kern = copy.deepcopy(stock)
qk.patch_qwen4_qsa(holder_of(kern))
ca, cb = [KVCache(), KVCache()], [KVCache(), KVCache()]
for s0 in range(0, 3000, 1024):
    xp = (mx.random.normal((1, min(1024, 3000 - s0), ARGS.hidden_size)) * 0.5).astype(mx.bfloat16)
    mx.eval(stock(xp, "causal", ca), kern(xp, "causal", cb))
q32 = mx.random.normal((1, 4, 3, 128)).astype(mx.float32)
ft, fv = qk._select_stock_rows(kern.indexer, q32, cb[1], 3000)
kt, kv = qk.select_rows(kern.indexer, q32, cb[1].values, 3000)
mx.eval(ft, fv, kt, kv)
check("the fallback selection is the kernels' at every kept position",
      bool(mx.array_equal(fv, kv)) and bool(mx.array_equal(mx.where(fv, ft, -1).astype(mx.int64), mx.where(kv, kt, -1).astype(mx.int64))))

print(f"\n{count - len(fails)}/{count} checks passed")
if fails:
    raise SystemExit(1)
