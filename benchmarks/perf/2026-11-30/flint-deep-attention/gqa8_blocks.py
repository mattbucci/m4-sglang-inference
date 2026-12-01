"""MLX's one-row kernel at Flint's shape under MLX_SDPA_BLOCKS (issue #26)."""
import json, os, statistics, sys, time
import mlx.core as mx
HQ, HKV, D, LAYERS = 32, 4, 128, 13
out = {}
for S in (32768, 65536, 131072):
    q = mx.random.normal((1, HQ, 1, D)).astype(mx.bfloat16)
    kv = [(mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16), mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)) for _ in range(LAYERS)]
    mx.eval(q, kv); gb = 2 * HKV * S * D * 2 / 1e9; row = {}
    for blocks in (0, 256, 512, 1024, 2048, 4096):
        if blocks: os.environ["MLX_SDPA_BLOCKS"] = str(blocks)
        else: os.environ.pop("MLX_SDPA_BLOCKS", None)
        def serial():
            for k, v in kv:
                mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5))
        serial(); xs = []
        for _ in range(15):
            t0 = time.perf_counter(); serial(); xs.append(time.perf_counter() - t0)
        ms = statistics.median(xs) * 1e3 / LAYERS
        row[blocks or "stock"] = {"ms": round(ms, 3), "gbs": round(gb / ms * 1e3)}
    out[S] = row; print(S, json.dumps(row), flush=True); del kv
json.dump(out, open(sys.argv[1], "w"), indent=1)
