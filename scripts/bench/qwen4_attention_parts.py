#!/usr/bin/env python3
"""What Qwen4's ten attention layers spend on a decode row beyond their weight bytes. Raw MLX.

The census puts the attention layers at 1.25 ms of an 11.7 ms step at 24 tokens, against about
0.7 ms of weights (the folded q/k/v/indexer projection and o_proj). This probe knocks out one part
of the layer's decode path at a time and times the pipelined full-model step, as
``mlx_host_delay_probe.py`` does, with the preset's folds and kernels (030, 086, 088 to 091) and
five-part submission:

  idx_pool   the indexer cache keeps its raw keys but skips the block key (window mean, norm,
             RoPE, the values write)
  idx_cache  the indexer cache is not touched at all (the indexer sees one key and returns)
  rope_norm  q/k RMSNorms and RoPE are the identity (attention and indexer)
  sdpa       the attention itself returns its queries (under the indexer's budget; past it patch
             091's kernels attend and this arm changes nothing)
  kv_write   both caches advance without writing the new rows

The drop against ``base`` is that part's marginal cost; the arms are timed in order, then in
reverse, and pooled. Knock-outs leave the caches wrong, which changes no timing.

  python scripts/bench/qwen4_attention_parts.py --depths 24,8192 --out <json>
  (sglang-101-qwen4 env; MLX_MAX_MB_PER_BUFFER=200 as the preset; no server may be running)
"""
import argparse
import json
import os
import statistics
import sys

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_decode_census as census  # noqa: E402
from mlx_host_delay_probe import pipelined  # noqa: E402

FUSIONS = ["moe_router", "decode_linears", "qwen4_hc", "qwen4_gdn", "qwen4_moe", "qwen4_qsa"]
ARMS = ["base", "idx_pool", "idx_cache", "rope_norm", "sdpa", "kv_write"]


class _Identity:
    def __call__(self, x, *a, **k):
        return x


def knock_out(arm, model):
    """Install ``arm``'s knock-out; returns a function that undoes it."""
    from mlx_lm.models import cache as cache_mod
    from mlx_lm.models.qwen4_exp import layers

    undo = []

    def setattr_(obj, name, value):
        old = obj.__dict__[name]
        setattr(obj, name, value)
        undo.append(lambda: setattr(obj, name, old))

    if arm == "idx_pool":
        def pool_free(self, raw_k, cache, pad, blocks):
            return cache.update_and_fetch(raw_k[:, None], raw_k[:, None])[0][:, 0]
        setattr_(layers.QSAIndexer, "_update_cache", pool_free)
    elif arm == "idx_cache":
        setattr_(layers.QSAIndexer, "_update_cache", lambda self, raw_k, cache, pad, blocks: raw_k)
    elif arm == "rope_norm":
        setattr_(layers, "_rope", lambda x, *a, **k: x)
        # The attention's and indexer's norms and the indexer's block-key RoPE, not the model's
        # other norms: their classes become identities for the arm.
        for _, m in model.named_modules():
            if isinstance(m, layers.Attention):
                for owner, names in ((m, ("q_norm", "k_norm")),
                                     (m.indexer, ("q_layernorm", "k_layernorm", "rope"))):
                    for name in names:
                        mod = getattr(owner, name)
                        old_cls = mod.__class__
                        mod.__class__ = type(f"Identity{old_cls.__name__}", (_Identity, old_cls), {})
                        undo.append(lambda mod=mod, old_cls=old_cls: setattr(mod, "__class__", old_cls))
    elif arm == "sdpa":
        setattr_(layers, "scaled_dot_product_attention", lambda q, k, v, **kw: q)
    elif arm == "kv_write":
        stock = cache_mod.KVCache.update_and_fetch

        def no_write(self, keys, values):
            if self.keys is None or self.offset + keys.shape[2] > self.keys.shape[2]:
                return stock(self, keys, values)
            self.offset += keys.shape[2]
            return self.keys_and_values()
        setattr_(cache_mod.KVCache, "update_and_fetch", no_write)
    elif arm != "base":
        raise SystemExit(f"unknown arm {arm!r}")
    return lambda: [u() for u in reversed(undo)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--depths", default="24,8192")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--steps", type=int, default=96)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    mx.set_cache_limit(4 * 2**30)
    model_dir = census.resolve_model_dir(a.model)
    eng = census.Engine(model_dir)
    census.install_fusions(eng.model, FUSIONS)
    from sglang.srt.hardware_backend.mlx.decode_submit import patch_decode_submit_layers

    patch_decode_submit_layers(layers=eng.layers, parts=5)
    arms = a.arms.split(",")
    depths = [int(d) for d in a.depths.split(",")]
    ids = census.prompt_ids(model_dir, max(depths) + 8)
    res = {"model": a.model, "fusions": FUSIONS, "depths": []}
    for depth in depths:
        eng.prefill(ids[:depth], 1024)
        y = mx.array([ids[depth - 1]], dtype=mx.int32)
        y, _ = pipelined(eng.step_full, y, 16, 0.0)
        pooled = {arm: [] for arm in arms}
        for arm in arms + arms[::-1]:
            undo = knock_out(arm, eng.model)
            try:
                y, _ = pipelined(eng.step_full, y, 8, 0.0)
                y, ms = pipelined(eng.step_full, y, a.steps // 2, 0.0)
            finally:
                undo()
            pooled[arm].extend(ms)
        base = statistics.median(pooled["base"])
        row = {"depth": depth, "ms": {}}
        for arm in arms:
            med = statistics.median(pooled[arm])
            row["ms"][arm] = round(med, 3)
            print(f"depth {depth}: {arm:>9} {med:.3f} ms a step ({med - base:+.3f})", flush=True)
        res["depths"].append(row)
        mx.clear_cache()
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
