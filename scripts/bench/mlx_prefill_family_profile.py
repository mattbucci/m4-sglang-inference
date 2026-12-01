#!/usr/bin/env python3
"""Raw-MLX probe: where a prefill chunk's time goes, by module family.

Each decoder layer's mixer (Gated DeltaNet or attention) and MLP (the routed
experts on a MoE) is wrapped so its input is evaluated before the call and its
output after it; the time between is that module's. The unwrapped chunk time
is measured first, so the sum of the synchronised families against it shows
what the synchronisation itself costs. Rows: the second chunk of a two-chunk
prompt (depth = one chunk), median of --passes.

usage: mlx_prefill_family_profile.py --model <repo or dir> [--chunk 4096] [--passes 3] [--out json]

Needs the GPU to itself.
"""
import argparse
import json
import os
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx.core as mx

import mlx_decode_census as census


class Timed:
    def __init__(self, inner, sink, key):
        self.inner, self.sink, self.key = inner, sink, key

    def __call__(self, x, *a, **k):
        mx.eval(x)
        t0 = time.perf_counter()
        out = self.inner(x, *a, **k)
        mx.eval(out)
        self.sink[self.key] = self.sink.get(self.key, 0.0) + time.perf_counter() - t0
        return out

    def __getattr__(self, name):
        return getattr(self.inner, name)


def chunk_time(eng, ids, chunk):
    eng.new_cache()
    times = []
    for i in range(0, len(ids), chunk):
        part = mx.array(ids[i : i + chunk], dtype=mx.int32)[None]
        t0 = time.perf_counter()
        eng.lm(part, cache=eng.cache, skip_logits=True) if eng.vlm else eng.trunk_module(part, cache=eng.cache)
        mx.eval(eng.cache_arrays())
        times.append(time.perf_counter() - t0)
    return times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--chunk", type=int, default=4096)
    ap.add_argument("--passes", type=int, default=3)
    ap.add_argument("--out")
    a = ap.parse_args()
    model_dir = census.resolve_model_dir(a.model)
    eng = census.Engine(model_dir)
    ids = census.prompt_ids(model_dir, 2 * a.chunk)
    chunk_time(eng, ids, a.chunk)  # warm
    plain = statistics.median(chunk_time(eng, ids, a.chunk)[1] for _ in range(a.passes))

    sink, saved = {}, []
    for layer in eng.layers:
        for attr in ("linear_attn", "self_attn", "mlp", "mixer", "block_sparse_moe"):
            inner = getattr(layer, attr, None)
            if inner is not None and callable(inner):
                saved.append((layer, attr, inner))
                setattr(layer, attr, Timed(inner, sink, attr))
    runs = []
    for _ in range(a.passes):
        sink.clear()
        eng.new_cache()
        first = mx.array(ids[: a.chunk], dtype=mx.int32)[None]
        eng.lm(first, cache=eng.cache, skip_logits=True) if eng.vlm else eng.trunk_module(first, cache=eng.cache)
        mx.eval(eng.cache_arrays())
        sink.clear()
        part = mx.array(ids[a.chunk :], dtype=mx.int32)[None]
        t0 = time.perf_counter()
        eng.lm(part, cache=eng.cache, skip_logits=True) if eng.vlm else eng.trunk_module(part, cache=eng.cache)
        mx.eval(eng.cache_arrays())
        runs.append((time.perf_counter() - t0, dict(sink)))
    for layer, attr, inner in saved:
        setattr(layer, attr, inner)
    synced = statistics.median(r[0] for r in runs)
    fam = {k: statistics.median(r[1].get(k, 0.0) for r in runs) for k in runs[0][1]}
    counts = {}
    for _, attr, _ in saved:
        counts[attr] = counts.get(attr, 0) + 1
    out = {
        "model": a.model, "chunk": a.chunk,
        "plain_chunk_s": round(plain, 4), "plain_tok_s": round(a.chunk / plain, 1),
        "synced_chunk_s": round(synced, 4),
        "families": {k: {"layers": counts[k], "s": round(v, 4), "ms_per_layer": round(1e3 * v / counts[k], 2),
                         "share_of_synced": round(v / synced, 3)} for k, v in fam.items()},
        "outside_families_s": round(synced - sum(fam.values()), 4),
    }
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
