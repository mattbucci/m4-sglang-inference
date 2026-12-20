#!/usr/bin/env python3
"""GPU ms of qwen36's decode-row parts (issue #25), raw MLX with the preset's folds (030 router, 031
GatedDeltaNet front, 037 linear groups): one GatedDeltaNet mixer, one MoE block, one attention mixer,
each repeated in one graph so the host drops out, and the pipelined step.
  python qwen36_parts.py --out <json>   (sglang-100 env, repo root)"""
import argparse, json, statistics, sys, time
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import mlx_decode_census as c

ap = argparse.ArgumentParser()
ap.add_argument("--depth", type=int, default=1024)
ap.add_argument("--out", required=True)
a = ap.parse_args()
mx.set_cache_limit(4 << 30)
d = c.resolve_model_dir("mlx-community/Qwen3.6-35B-A3B-4bit")
eng = c.Engine(d)
c.install_fusions(eng.model, ["moe_router", "gdn_front", "decode_linears"])
ids = c.prompt_ids(d, a.depth)
eng.prefill(ids, 1024)
layers = eng.layers
gi = next(i for i, l in enumerate(layers) if l.is_linear)
ai = next(i for i, l in enumerate(layers) if not l.is_linear)
gdn, moe, attn = layers[gi].linear_attn, layers[gi].mlp, layers[ai].self_attn
gcache, acache = eng.cache[gi], eng.cache[ai]


def timed(fn, n=24, reps=5):
    out = []
    mx.eval(fn(2))
    for _ in range(reps):
        t0 = time.perf_counter()
        mx.eval(fn(n))
        out.append((time.perf_counter() - t0) * 1e3 / n)
    return round(statistics.median(out), 4)


x = (mx.random.normal((1, 1, gdn.hidden_size)) * 0.5).astype(mx.bfloat16)
mx.eval(x)


def run_gdn(n):
    outs = []
    for _ in range(n):
        saved = list(gcache.cache)
        outs.append(gdn(x, None, gcache))
        gcache.cache = saved
    return outs


def run_attn(n):
    outs = []
    off = acache.offset
    for _ in range(n):
        outs.append(attn(x, None, acache))
        acache.offset = off
    return outs


counts = {"gdn": sum(l.is_linear for l in layers), "attention": sum(not l.is_linear for l in layers), "moe": len(layers)}
parts = {"gdn": timed(run_gdn), "moe": timed(lambda n: [moe(x + 0.001 * i) for i in range(n)]), "attention": timed(run_attn)}
y = mx.array([ids[-1]], dtype=mx.int32)
y, piped = c.loop_pipelined(eng.step_full, y, 64)
res = {"depth": a.depth, "parts_ms": parts, "counts": counts, "per_step_ms": {k: round(v * counts[k], 2) for k, v in parts.items()},
       "pipelined_step_ms": round(statistics.median(piped), 3)}
print(json.dumps(res))
json.dump(res, open(a.out, "w"), indent=1)
