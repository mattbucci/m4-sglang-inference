#!/usr/bin/env python3
"""Fewer attention bytes a decode step for Flint at depth (#26): one decode query against its full-attention
cache (32 query heads on 4 KV heads of 128, 13 layers a step), raw MLX, synthetic tensors.

The fold kernel has the layout of MLX's sdpa_vector_2pass_1: a threadgroup is the eight query heads of one KV
head, it walks every BLOCKS-th row, and TK rows are loaded before any is used. A second launch merges the
blocks. Arms, ms for the 13 visits:
  mlx     MLX's SDPA over bf16 keys and values, at patch 073's block count
  bf16    the fold kernel over the same rows (control: what this kernel costs against MLX's)
  int8r   int8 keys and values, one float16 scale a row (half the bytes)
  int8c   int8 keys and values, one scale a channel, folded into the query and the output (no scale loads)
visit-int8-contiguous.* is a first kernel, one query head a threadgroup over a contiguous run of rows: slower
than MLX's in every arm (its bf16 control 26.5 ms against 16.9 at 131K).
  python visit_int8.py --out visit-int8.json   (sglang-101 env)"""
import argparse, json, os, statistics, time
import mlx.core as mx

ap = argparse.ArgumentParser()
ap.add_argument("--depths", default="32768,65536,131072")
ap.add_argument("--layers", type=int, default=13)
ap.add_argument("--reps", type=int, default=9)
ap.add_argument("--blocks", default="192,384,768")
ap.add_argument("--tk", default="4,8")
ap.add_argument("--out", required=True)
a = ap.parse_args()
HQ, HKV, D = 32, 4, 128
SCALE = D ** -0.5

FOLD = """
    uint kv = threadgroup_position_in_grid.x, block = threadgroup_position_in_grid.z;
    uint head = kv * (HQ / HKV) + thread_position_in_threadgroup.y, lane = thread_index_in_simdgroup;
    int n = keys_shape[1], B = threadgroups_per_grid.z;
    float4 q = ((const device float4*)(queries + head * 128))[lane];
    const device vec<KT, 4>* k = (const device vec<KT, 4>*)(keys + (size_t(kv) * n + block) * 128) + lane;
    const device vec<KT, 4>* v = (const device vec<KT, 4>*)(values + (size_t(kv) * n + block) * 128) + lane;
    const device half* ks = kscale + size_t(kv) * n + block;
    const device half* vs = vscale + size_t(kv) * n + block;
    float4 o = 0; float top = -INFINITY, sum = 0;
    int i = block;
    for (; i + (TK - 1) * B < n; i += TK * B) {
        vec<KT, 4> kr[TK], vr[TK]; half sr[TK], wr[TK];
        for (int t = 0; t < TK; t++) kr[t] = k[t * B * 32];
        for (int t = 0; t < TK; t++) vr[t] = v[t * B * 32];
        if (ROW) for (int t = 0; t < TK; t++) { sr[t] = ks[t * B]; wr[t] = vs[t * B]; }
        for (int t = 0; t < TK; t++) {
            float s = simd_sum(dot(q, float4(kr[t])));
            if (ROW) s *= float(sr[t]);
            float m = max(top, s);
            float f = fast::exp(top - m), e = fast::exp(s - m);
            top = m; sum = sum * f + e;
            o = o * f + (ROW ? e * float(wr[t]) : e) * float4(vr[t]);
        }
        k += TK * B * 32; v += TK * B * 32; ks += TK * B; vs += TK * B;
    }
    for (; i < n; i += B) {
        float s = simd_sum(dot(q, float4(*k)));
        if (ROW) s *= float(*ks);
        float m = max(top, s);
        float f = fast::exp(top - m), e = fast::exp(s - m);
        top = m; sum = sum * f + e;
        o = o * f + (ROW ? e * float(*vs) : e) * float4(*v);
        k += B * 32; v += B * 32; ks += B; vs += B;
    }
    size_t at = size_t(head) * B + block;
    ((device float4*)(acc + at * 128))[lane] = o;
    if (lane == 0) { tops[at] = top; sums[at] = sum; }
"""
fold = mx.fast.metal_kernel(name="kv_fold2", input_names=["queries", "keys", "values", "kscale", "vscale"],
                            output_names=["acc", "tops", "sums"], source=FOLD,
                            header="#include <metal_simdgroup>\nusing namespace metal;\n")
ONE = mx.ones((64,), dtype=mx.float16)  # under 8 elements MLX binds an input as constant, not device


def visit(q, k, v, ks, vs, blocks, tk, qmul=None, omul=None):
    q = q.astype(mx.float32) * SCALE
    if qmul is not None:
        q = (q.reshape(HKV, -1, D) * qmul[:, None]).reshape(HQ, D)
    acc, tops, sums = fold(
        inputs=[q, k, v, ONE if ks is None else ks, ONE if vs is None else vs],
        template=[("KT", k.dtype), ("ROW", ks is not None), ("TK", tk), ("HQ", HQ), ("HKV", HKV)],
        grid=(HKV * 32, HQ // HKV, blocks), threadgroup=(32, HQ // HKV, 1),
        output_shapes=[(HQ, blocks, D), (HQ, blocks), (HQ, blocks)], output_dtypes=[mx.float32] * 3)
    f = mx.exp(tops - tops.max(axis=1, keepdims=True))
    o = (acc * f[..., None]).sum(axis=1) / (sums * f).sum(axis=1, keepdims=True)
    if omul is not None:
        o = (o.reshape(HKV, -1, D) * omul[:, None]).reshape(HQ, D)
    return o.astype(mx.bfloat16)


def quant(x, axis):
    s = (mx.abs(x).max(axis=axis, keepdims=True).astype(mx.float32) / 127).astype(mx.float16)
    q = mx.clip(mx.round(x.astype(mx.float32) / s.astype(mx.float32)), -127, 127).astype(mx.int8)
    return q, s.squeeze(axis)


def timed(fn):
    mx.eval(fn()); mx.eval(fn())
    out = []
    for _ in range(a.reps):
        t0 = time.perf_counter(); mx.eval(fn()); out.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(out), 2)


res = []
for n in [int(x) for x in a.depths.split(",")]:
    mx.random.seed(0)
    rnd = lambda *s: (mx.random.normal(s) * 0.5).astype(mx.bfloat16)
    L = [(rnd(HQ, D), rnd(HKV, n, D), rnd(HKV, n, D)) for _ in range(a.layers)]
    mx.eval(L)
    R = [quant(k, -1) + quant(v, -1) for _, k, v in L]
    C = [quant(k, 1) + quant(v, 1) for _, k, v in L]
    mx.eval(R, C)
    os.environ["MLX_SDPA_BLOCKS"] = str(192 if n <= 40000 else 384 if n <= 80000 else 768)
    ref = lambda: [mx.fast.scaled_dot_product_attention(q[None, :, None], k[None], v[None], scale=SCALE) for q, k, v in L]
    r0 = ref(); mx.eval(r0)
    row = {"keys": n, "bus_ms_bf16": round(a.layers * 2 * HKV * n * D * 2 / 243e9 * 1e3, 2), "mlx": timed(ref)}
    print(n, "bus", row["bus_ms_bf16"], "mlx", row["mlx"], flush=True)
    for b in [int(x) for x in a.blocks.split(",")]:
        for tk in [int(x) for x in a.tk.split(",")]:
            arms = {
                "bf16": lambda: [visit(q, k, v, None, None, b, tk) for q, k, v in L],
                "int8r": lambda: [visit(q, z[0], z[2], z[1], z[3], b, tk) for (q, _, _), z in zip(L, R)],
                "int8c": lambda: [visit(q, z[0], z[2], None, None, b, tk, z[1], z[3]) for (q, _, _), z in zip(L, C)],
            }
            line = []
            for name, fn in arms.items():
                o = fn(); mx.eval(o)
                err = max(float(mx.abs(x.astype(mx.float32) - y[0, :, 0].astype(mx.float32)).max()) for x, y in zip(o, r0))
                t = timed(fn); row[f"{name}/b{b}/tk{tk}"] = {"ms": t, "err": round(err, 5)}
                line.append(f"{name} {t} ({err:.5f})")
            print(f"  blocks {b} tk {tk}: " + "  ".join(line), flush=True)
    row["mlx_again"] = timed(ref); print("  mlx again", row["mlx_again"], flush=True)
    res.append(row)
json.dump(res, open(a.out, "w"), indent=1)
