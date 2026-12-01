"""SDPA over one prefill chunk, queries split into blocks that each read only
the keys at or before their last row. Random inputs; qwen36's attention shape
by default (16 heads of 256, 2 KV heads). Bits are compared with the one-call
result."""
import json, statistics, sys, time
import mlx.core as mx
H, KV, D = (int(v) for v in (sys.argv[1] if len(sys.argv) > 1 else "16,2,256").split(","))
sdpa = mx.fast.scaled_dot_product_attention
def t(fn, n=5):
    mx.eval(fn()); xs = []
    for _ in range(n):
        t0 = time.perf_counter(); mx.eval(fn()); xs.append(time.perf_counter() - t0)
    return round(statistics.median(xs) * 1e3, 2)
out = []
for R in (4096, 2048, 1024):
    for depth in (0, 4096, 28672):
        K = depth + R
        q = mx.random.normal((1, H, R, D)).astype(mx.bfloat16); k = mx.random.normal((1, KV, K, D)).astype(mx.bfloat16); v = mx.random.normal((1, KV, K, D)).astype(mx.bfloat16)
        i = mx.arange(depth, K)[:, None]; j = mx.arange(K)[None]
        mask = mx.where(j <= i, 0.0, -mx.inf).astype(mx.bfloat16); mx.eval(q, k, v, mask)
        def blocks(b):
            return mx.concatenate([sdpa(q[:, :, a:a + b], k[:, :, :depth + a + b], v[:, :, :depth + a + b], scale=D ** -0.5,
                                        mask=mask[a:a + b, :depth + a + b]) for a in range(0, R, b)], axis=2)
        full = sdpa(q, k, v, scale=D ** -0.5, mask=mask); mx.eval(full)
        row = {"queries": R, "depth": depth, "one_call_ms": t(lambda: sdpa(q, k, v, scale=D ** -0.5, mask=mask))}
        for b in (2048, 1024, 512, 256, 128):
            if b < R:
                row[f"blocks_{b}_ms"] = t(lambda: blocks(b))
                row[f"blocks_{b}_bits_differ"] = int(mx.sum(blocks(b).astype(mx.float32) != full.astype(mx.float32)).item())
        out.append(row); print(json.dumps(row), flush=True)
        del q, k, v, mask, full; mx.clear_cache()
json.dump(out, open(sys.argv[2], "w"), indent=1) if len(sys.argv) > 2 else None
