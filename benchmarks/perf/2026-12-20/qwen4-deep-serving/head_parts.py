# Does a head draft step at depth copy its cache buffers? Peak-memory rise per step tells.
import os, sys, time, statistics
import mlx.core as mx
sys.path.insert(0, "scripts/bench")
import mlx_decode_census as census
from sglang.srt.hardware_backend.mlx.qwen4_mtp_draft import _context_cls, load_qwen4_mtp

mx.set_cache_limit(4 << 30)
eng = census.Engine(census.resolve_model_dir("mlx-community/Qwen4-35B-A3B-4bit"))
draft = load_qwen4_mtp(os.path.expanduser("~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp"), eng.lm, quantize_bits=8)
ctx = _context_cls()(draft)
width = draft.head.hc * draft.head.d
depth = int(sys.argv[1]) if len(sys.argv) > 1 else 122880
fed = 0
while fed < depth:
    n = min(1024, depth - fed)
    ctx.commit((mx.random.normal((1, n, width)) * 0.5).astype(mx.bfloat16), fed)
    ctx._feed_held(mx.random.randint(0, 1000, (n,)).tolist())
    fed += n
last = ctx.last_hidden
embed = draft._input_embed(mx.array([[1]], dtype=mx.int32)) * draft._input_embed_scale
mx.eval(embed, last)
kv, idx = ctx.cache[0].caches
print("kv keys", kv.keys.shape, "MB", kv.keys.nbytes / 2**20, "offset", kv.offset)

def step(trim=True):
    out = draft._forward_hidden(embed, last, ctx.cache)
    mx.eval(out)
    if trim:
        for entry in ctx.cache:
            entry.trim(1)

for _ in range(6): step()
for label, trim in (("write then trim (a draft step)", True), ("write, no trim (appending)", False)):
    rises, ms = [], []
    for _ in range(24):
        mx.eval(kv.keys, kv.values, idx.keys, idx.values)
        base = mx.get_active_memory(); mx.reset_peak_memory()
        t = time.perf_counter(); step(trim); ms.append((time.perf_counter() - t) * 1e3)
        rises.append((mx.get_peak_memory() - base) / 2**20)
    print(f"{label}: {statistics.median(ms):.2f} ms a step, peak memory rise {statistics.median(rises):.0f} MB (max {max(rises):.0f})")

# The parts of a step at this depth: attention alone against the whole layer.
layer = draft.head.layers[0]
attn = layer.self_attn
x = (mx.random.normal((1, 1, draft.head.d)) * 0.5).astype(mx.bfloat16)
def attn_step():
    out = attn(x, None, ctx.cache[0])
    mx.eval(out)
    for entry in ctx.cache: entry.trim(1)
for _ in range(6): attn_step()
ms = []
for _ in range(24):
    t = time.perf_counter(); attn_step(); ms.append((time.perf_counter() - t) * 1e3)
print(f"attention alone: {statistics.median(ms):.2f} ms")
def idx_step():
    sel = attn.indexer(x, ctx.cache[0][1], None)
    mx.eval(sel)
    ctx.cache[0][1].trim(1)
for _ in range(6): idx_step()
ms = []
for _ in range(24):
    t = time.perf_counter(); idx_step(); ms.append((time.perf_counter() - t) * 1e3)
print(f"indexer alone (cache update and selection): {statistics.median(ms):.2f} ms")
