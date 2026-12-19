#!/usr/bin/env python3
"""What Qwen4's sparse-attention decode path costs a GPU-paced step. Raw MLX, the preset's folds and
kernels on (030, 086, 088, 089, 090). From a fresh prefill at --depth, the pipelined step's median for:

  base       the preset as it runs
  fixsel     the indexer's selection (scores, top-k, positions, mask) replaced by one made at the
             first decode step and reused; the indexer cache is still written every step
  fixsel+ng  that, and the attention reads a contiguous slice of the cache as long as the selection
             (plain SDPA, no gather, no mask) instead of gathering the picked rows

Not a correct forward in the knock-out arms: an upper bound on what fusing each part can return.

  python knockout.py --depth 8192 --arms base,fixsel,fixsel+ng,base   (sglang-100-qwen4 env, repo root)
"""
import argparse, json, statistics, sys, time
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import mlx_decode_census as c
from mlx_lm.models.qwen4_exp import layers as L

ap = argparse.ArgumentParser()
ap.add_argument("--depth", type=int, default=8192)
ap.add_argument("--arms", default="base,fixsel,fixsel+ng,base")
ap.add_argument("--steps", type=int, default=150)
ap.add_argument("--out", default="")
a = ap.parse_args()
mx.set_cache_limit(4 * 2**30)
d = c.resolve_model_dir("mlx-community/Qwen4-35B-A3B-4bit")
eng = c.Engine(d)
c.install_fusions(eng.model, ["moe_router", "decode_linears", "qwen4_hc", "qwen4_gdn", "qwen4_moe"])
ids = c.prompt_ids(d, a.depth)

stock_indexer = L.QSAIndexer.__call__
stock_sparse = L.Attention._sparse_attention
MODE = {"arm": "base"}
FIXED = {}


def indexer_call(self, x, cache=None, positions=None):
    if MODE["arm"] == "base" or x.shape[1] != 1:
        return stock_indexer(self, x, cache, positions)
    key = id(self)
    if key not in FIXED:
        sel = stock_indexer(self, x, cache, positions)
        if sel is not None:
            mx.eval(*sel)
        FIXED[key] = sel
        return sel
    # Keep the cache write; skip the selection.
    B, S, _ = x.shape
    qk = self.index_qk_proj(x)
    raw_k = qk[..., self.n_heads * self.head_dim:].reshape(B, S, self.head_dim)
    self._update_cache(raw_k, cache, None, None)
    return FIXED[key]


def sparse_call(self, q, keys, values, tok, valid):
    if MODE["arm"] != "fixsel+ng" or q.shape[2] != 1:
        return stock_sparse(self, q, keys, values, tok, valid)
    n = tok.shape[-1]
    return mx.fast.scaled_dot_product_attention(q, keys[:, :, :n], values[:, :, :n], scale=self.scale)


L.QSAIndexer.__call__ = indexer_call
L.Attention._sparse_attention = sparse_call


def measure(arm):
    MODE["arm"] = arm
    FIXED.clear()
    eng.new_cache()
    eng.prefill(ids, 2048)
    y = mx.array([ids[-1]], dtype=mx.int32)
    y, _ = c.loop_pipelined(eng.step_full, y, 24)
    nxt = eng.step_full(y)
    mx.async_eval(nxt)
    total = []
    for _ in range(a.steps):
        t0 = time.perf_counter()
        ahead = eng.step_full(nxt)
        mx.async_eval(ahead)
        nxt.item()
        total.append((time.perf_counter() - t0) * 1e3)
        nxt = ahead
    mx.eval(nxt)
    return {"arm": arm, "depth": a.depth, "steps": a.steps, "step_ms": round(statistics.median(total), 3)}


for arm in a.arms.split(","):
    row = measure(arm)
    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
