"""One-row attention visit at Flint's shape (32 query heads on 4 KV heads of
128) at depth: MLX's kernel against the shared-load kernel (issue #26)."""
import json, statistics, sys, time
import mlx.core as mx
from sglang.srt.hardware_backend.mlx import gqa_shared_attention as g
from sglang.srt.hardware_backend.mlx import inkling2_verify_attention as sk

HQ, HKV, D = 32, 4, 128
g.MIN_HEAD_WIDTH = 128
LAYERS = 13


def t(fn, n=15):
    mx.eval(fn()); xs = []
    for _ in range(n):
        t0 = time.perf_counter(); mx.eval(fn()); xs.append(time.perf_counter() - t0)
    return statistics.median(xs) * 1e3


out = {"arch": mx.device_info().get("architecture")}
for S in (8192, 32768, 65536, 131072):
    mx.random.seed(0)
    q = mx.random.normal((1, HQ, 1, D)).astype(mx.bfloat16)
    # one key/value pair per layer so every visit reads cold memory, as a decode step does
    kv = [(mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16), mx.random.normal((1, HKV, S, D)).astype(mx.bfloat16)) for _ in range(LAYERS)]
    mx.eval(q, kv)
    gb = 2 * HKV * S * D * 2 / 1e9
    scale = D ** -0.5
    row = {"state_mb_per_layer": round(gb * 1e3, 1), "mlx_blocks": sk._blocks(S, HQ // HKV)}

    def stock_one(i=0):
        return mx.fast.scaled_dot_product_attention(q, kv[i][0], kv[i][1], scale=scale)

    def stock_all():
        return [mx.fast.scaled_dot_product_attention(q, k, v, scale=scale) for k, v in kv]

    def stock_serial():
        for k, v in kv:
            mx.eval(mx.fast.scaled_dot_product_attention(q, k, v, scale=scale))
        return q

    ms = t(stock_one); row["mlx_one_ms"] = round(ms, 3); row["mlx_one_gbs"] = round(gb / ms * 1e3)
    ms = t(stock_serial) / LAYERS; row["mlx_serial_ms"] = round(ms, 3); row["mlx_serial_gbs"] = round(gb / ms * 1e3)
    ref = stock_one(); mx.eval(ref)
    for hpg in (1, 2, 4, 8):
        g.HEADS_PER_GROUP = hpg
        for blocks in (None, 32 * max(1, S // (128 * 32)), 32 * max(1, S // (64 * 32))):
            orig = sk._blocks
            if blocks is not None:
                sk._blocks = lambda s, gqa, b=blocks: b
            try:
                o = g.shared_rows_attention(q, kv[0][0], kv[0][1], scale=scale)
                if o is None:
                    continue
                mx.eval(o)
                def serial():
                    for k, v in kv:
                        mx.eval(g.shared_rows_attention(q, k, v, scale=scale))
                    return q
                ms = t(serial) / LAYERS
                key = f"shared_hpg{hpg}_blocks{blocks or 'mlx'}"
                row[key + "_ms"] = round(ms, 3); row[key + "_gbs"] = round(gb / ms * 1e3)
                if blocks is None:
                    row[key + "_bit_equal"] = bool(mx.array_equal(o, ref).item())
                    row[key + "_max_abs"] = float(mx.abs(o.astype(mx.float32) - ref.astype(mx.float32)).max().item())
            finally:
                sk._blocks = orig
    out[S] = row
    print(S, json.dumps(row), flush=True)
    del kv
json.dump(out, open(sys.argv[1], "w"), indent=1)
