"""Finer block sweep at Flint's shape, arms interleaved over three rounds (issue #26)."""
import json, os, statistics, sys, time
import mlx.core as mx
HQ, HKV, D, LAYERS = [int(x) for x in os.environ.get("SHAPE", "32,4,128,13").split(",")]
BLOCKS = (0, 128, 192, 256, 384, 512, 768, 1024)
out = {"arch": mx.device_info().get("architecture")}
for S in (16384, 24576, 49152, 65536, 98304, 131072, 196608, 262144):
    q = mx.random.normal((1, HQ, 1, D)).astype(mx.bfloat16)
    kv = [(mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16), mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)) for _ in range(LAYERS)]
    mx.eval(q, kv); gb = 2 * HKV * S * D * 2 / 1e9
    xs = {b: [] for b in BLOCKS}
    def serial():
        for k, v in kv:
            mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5))
    for rnd in range(3):
        for blocks in (BLOCKS if rnd % 2 == 0 else BLOCKS[::-1]):
            if blocks: os.environ["MLX_SDPA_BLOCKS"] = str(blocks)
            else: os.environ.pop("MLX_SDPA_BLOCKS", None)
            serial(); serial()
            for _ in range(9):
                t0 = time.perf_counter(); serial(); xs[blocks].append(time.perf_counter() - t0)
    row = {str(b or "stock"): {"ms": round(statistics.median(v) * 1e3 / LAYERS, 3), "gbs": round(gb / (statistics.median(v) / LAYERS))} for b, v in xs.items()}
    out[S] = row; print(S, json.dumps(row), flush=True); del kv
json.dump(out, open(sys.argv[1], "w"), indent=1)
