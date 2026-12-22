#!/usr/bin/env python3
"""visit_group.py's arms interleaved: every round times each arm once, in a new random order, on freshly
allocated tensors every --fresh rounds, so drift and buffer placement fall on all arms alike.
  python visit_rounds.py --out visit-rounds.json   (sglang-101 env)"""
import random
import argparse, json, os, statistics, time
import mlx.core as mx

ap = argparse.ArgumentParser()
ap.add_argument("--depths", default="32768,65536,131072")
ap.add_argument("--layers", type=int, default=13)
ap.add_argument("--reps", type=int, default=9)
ap.add_argument("--blocks", default="128,192,384,768")
ap.add_argument("--fresh", type=int, default=5)
ap.add_argument("--out", required=True)
a = ap.parse_args()
HQ, HKV, D = 32, 4, 128
SCALE = D ** -0.5

FOLD = """
    uint kv = threadgroup_position_in_grid.x, block = threadgroup_position_in_grid.z;
    uint head = kv * (HQ / HKV) + thread_position_in_threadgroup.y, lane = thread_index_in_simdgroup;
    int n = keys_shape[1], B = threadgroups_per_grid.z;
    float4 q = ((const device float4*)(queries + head * 128))[lane];
    const device KS* k = (const device KS*)(keys + (size_t(kv) * n + block) * 128) + lane;
    const device VS* v = (const device VS*)(values + (size_t(kv) * n + block) * 128) + lane;
    float4 o = 0; float top = -1e30f, sum = 0;
    int i = block;
    for (; i + (TK - 1) * B < n; i += TK * B) {
        KS kr[TK]; VS vr[TK];
        for (int t = 0; t < TK; t++) kr[t] = k[t * B * 32];
        for (int t = 0; t < TK; t++) vr[t] = v[t * B * 32];
#if GROUP
        float sc[TK]; float m = top;
        for (int t = 0; t < TK; t++) { sc[t] = simd_sum(DOT(q, KF(kr[t]))); m = max(m, sc[t]); }
        float f = fast::exp(top - m); top = m; sum *= f; o *= f;
        for (int t = 0; t < TK; t++) { float e = fast::exp(sc[t] - m); sum += e; o = fma(float4(e), VF(vr[t]), o); }
#else
        for (int t = 0; t < TK; t++) {
            float s = simd_sum(DOT(q, KF(kr[t])));
            STEP(VF(vr[t]))
        }
#endif
        k += TK * B * 32; v += TK * B * 32;
    }
    for (; i < n; i += B) {
        float s = simd_sum(DOT(q, KF(*k)));
        STEP(VF(*v))
        k += B * 32; v += B * 32;
    }
    size_t at = size_t(head) * B + block;
    ((device float4*)(acc + at * 128))[lane] = o;
    if (lane == 0) { tops[at] = top; sums[at] = sum; }
"""
BF = ("bfloat4", "float4(x)")
FORMS = {  # storage type and conversion, keys then values, then the dot
    "bf16": BF + BF + ("dot(a, b)",),
    "char": ("char4", "float4(x)") * 2 + ("dot(a, b)",),
    "half": ("char4", "float4(half4(x))") * 2 + ("dot(a, b)",),
    "snorm": ("uint", "unpack_snorm4x8_to_float(x)") * 2 + ("dot(a, b)",),
    "snormh": ("uint", "float4(unpack_snorm4x8_to_half(x))") * 2 + ("dot(a, b)",),
    "hdot": ("uint", "unpack_snorm4x8_to_half(x)", "uint", "float4(unpack_snorm4x8_to_half(x))", "float(dot(half4(a), b))"),
    "k8": ("uint", "unpack_snorm4x8_to_float(x)") + BF + ("dot(a, b)",),
}
EAGER = ("{ float m = max(top, s); float f = fast::exp(top - m), e = fast::exp(s - m); top = m; "
         "sum = sum * f + e; o = o * f + e * (V); }")
FORMS = {n: FORMS[n] for n in ("bf16", "snormh", "k8")}
KERNELS = {
    name + tag: mx.fast.metal_kernel(
        name=f"kv_fold_{name}{tag[1:]}", input_names=["queries", "keys", "values"], output_names=["acc", "tops", "sums"], source=FOLD,
        header=f"#include <metal_simdgroup>\nusing namespace metal;\n#define KS {ks}\n#define KF(x) ({kf})\n"
               f"#define VS {vs}\n#define VF(x) ({vf})\n#define DOT(a, b) ({dot})\n#define GROUP {step}\n#define STEP(V) {EAGER}\n")
    for name, (ks, kf, vs, vf, dot) in FORMS.items() for tag, step in (("", 0), ("-group", 1))}
UNIT = {"snormh": 127.0, "k8": 127.0, "snormh-group": 127.0, "k8-group": 127.0}


def visit(name, q, k, v, blocks, tk, qmul=None, omul=None):
    q = q.astype(mx.float32) * SCALE
    if qmul is not None:
        q = (q.reshape(HKV, -1, D) * (qmul * UNIT.get(name, 1.0))[:, None]).reshape(HQ, D)
    acc, tops, sums = KERNELS[name](
        inputs=[q, k, v], template=[("TK", tk), ("HQ", HQ), ("HKV", HKV)],
        grid=(HKV * 32, HQ // HKV, blocks), threadgroup=(32, HQ // HKV, 1),
        output_shapes=[(HQ, blocks, D), (HQ, blocks), (HQ, blocks)], output_dtypes=[mx.float32] * 3)
    f = mx.exp(tops - tops.max(axis=1, keepdims=True))
    o = (acc * f[..., None]).sum(axis=1) / (sums * f).sum(axis=1, keepdims=True)
    if omul is not None:
        o = (o.reshape(HKV, -1, D) * (omul * UNIT.get(name, 1.0))[:, None]).reshape(HQ, D)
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


def once(fn):
    t0 = time.perf_counter(); mx.eval(fn()); return (time.perf_counter() - t0) * 1e3


res = []
for n in [int(x) for x in a.depths.split(",")]:
    os.environ["MLX_SDPA_BLOCKS"] = str(192 if n <= 40000 else 384 if n <= 80000 else 768)
    times = {}
    for fresh in range(a.fresh):
        mx.random.seed(fresh); random.seed(fresh)
        rnd = lambda *s: (mx.random.normal(s) * 0.5).astype(mx.bfloat16)
        L = [(rnd(HQ, D), rnd(HKV, n, D), rnd(HKV, n, D)) for _ in range(a.layers)]
        mx.eval(L)
        C = [quant(k, 1) + quant(v, 1) for _, k, v in L]
        mx.eval(C)
        arms = {"mlx": lambda: [mx.fast.scaled_dot_product_attention(q[None, :, None], k[None], v[None], scale=SCALE) for q, k, v in L]}
        for b in [int(x) for x in a.blocks.split(",")]:
            arms[f"bf16-group/b{b}"] = lambda b=b: [visit("bf16-group", q, k, v, b, 8) for q, k, v in L]
            arms[f"k8-group/b{b}"] = lambda b=b: [visit("k8-group", q, z[0], v, b, 8, z[1]) for (q, _, v), z in zip(L, C)]
            arms[f"int8-group/b{b}"] = lambda b=b: [visit("snormh-group", q, z[0], z[2], b, 8, z[1], z[3]) for (q, _, _), z in zip(L, C)]
        for fn in arms.values():
            once(fn); once(fn)
        for _ in range(a.reps):
            for name in random.sample(list(arms), len(arms)):
                once(arms[name])  # the first visit after another arm is not timed
                times.setdefault(name, [[] for _ in range(a.fresh)])[fresh].append(once(arms[name]))
        del L, C, arms
        mx.clear_cache()
    row = {"keys": n}
    print(n, flush=True)
    for name, t in times.items():
        meds = [round(statistics.median(x), 2) for x in t]
        row[name] = {"median": round(statistics.median(sum(t, [])), 2), "per_alloc": meds}
        print(f"  {name:16s} {row[name]['median']:6.2f}  allocations {meds}", flush=True)
    res.append(row)
json.dump(res, open(a.out, "w"), indent=1)
