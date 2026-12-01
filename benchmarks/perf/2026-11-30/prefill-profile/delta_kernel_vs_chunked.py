import time, statistics, json
import mlx.core as mx
from mlx_vlm.models.qwen3_5 import gated_delta as gd
mx.random.seed(0)
R, Hk, Hv, D = 4096, 16, 32, 128
q = mx.random.normal((1,R,Hk,D)).astype(mx.bfloat16)*0.01; k = mx.random.normal((1,R,Hk,D)).astype(mx.bfloat16)*0.09
v = mx.random.normal((1,R,Hv,D)).astype(mx.bfloat16); a = mx.random.normal((1,R,Hv)).astype(mx.bfloat16); b = mx.random.normal((1,R,Hv)).astype(mx.bfloat16)
A_log = mx.random.normal((Hv,)); dt = mx.random.normal((Hv,))
g, beta = gd._compute_g_beta(A_log, a, b, dt); st = mx.zeros((1,Hv,D,D), dtype=mx.float32); mx.eval(q,k,v,g,beta,st)
print("g ndim", g.ndim, g.dtype, "q heads", Hk)
def t(fn, n=7):
    mx.eval(fn()); xs=[]
    for _ in range(n):
        t0=time.perf_counter(); mx.eval(fn()); xs.append(time.perf_counter()-t0)
    return round(statistics.median(xs)*1e3, 2)
res = {"kernel_ms": t(lambda: gd.gated_delta_kernel(q,k,v,g,beta,st,None))}
ref_o, ref_s = gd.gated_delta_kernel(q,k,v,g,beta,st,None)
for C in (32, 64, 128, 256):
    try:
        res[f"chunked_C{C}_ms"] = t(lambda: gd.gated_delta_chunked(q,k,v,g,beta,st,None,C=C))
        o, s = gd.gated_delta_chunked(q,k,v,g,beta,st,None,C=C)
        res[f"chunked_C{C}_relerr_out"] = float(mx.max(mx.abs(o.astype(mx.float32)-ref_o.astype(mx.float32))).item()/ (mx.max(mx.abs(ref_o.astype(mx.float32))).item()+1e-9))
    except Exception as e:
        res[f"chunked_C{C}"] = repr(e)[:200]
print(json.dumps(res, indent=1))
json.dump(res, open('benchmarks/perf/2026-11-30/prefill-profile/delta-kernel-vs-chunked.json','w'), indent=1)
