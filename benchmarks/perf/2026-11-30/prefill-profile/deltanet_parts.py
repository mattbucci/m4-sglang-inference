import sys, time, statistics, json
sys.path.insert(0, 'scripts/bench')
import mlx.core as mx, mlx.nn as nn
import mlx_decode_census as census
from mlx_vlm.models.qwen3_5 import gated_delta as gd
d = census.resolve_model_dir('mlx-community/Qwen3.6-35B-A3B-4bit'); eng = census.Engine(d)
def t(fn, n=7):
    mx.eval(fn()); xs=[]
    for _ in range(n):
        t0=time.perf_counter(); mx.eval(fn()); xs.append(time.perf_counter()-t0)
    return round(statistics.median(xs)*1e3, 2)
R=4096; out={}
for li in (0, 20):
    m = eng.layers[li].linear_attn
    x = mx.random.normal((1,R,2048)).astype(mx.bfloat16); mx.eval(x)
    qkv = m.in_proj_qkv(x); z = m.in_proj_z(x); b = m.in_proj_b(x); a = m.in_proj_a(x); mx.eval(qkv,z,b,a)
    ci = mx.concatenate([mx.zeros((1, m.conv_kernel_size-1, m.conv_dim), dtype=x.dtype), qkv], axis=1); mx.eval(ci)
    co = nn.silu(m.conv1d(ci)); mx.eval(co)
    q,k,v = [tt.reshape(1,R,h,dd) for tt,h,dd in zip(mx.split(co,[m.key_dim,2*m.key_dim],-1),[m.num_k_heads,m.num_k_heads,m.num_v_heads],[m.head_k_dim,m.head_k_dim,m.head_v_dim])]
    s = k.shape[-1]**-0.5; q = s*s*mx.fast.rms_norm(q,None,1e-6); k = s*mx.fast.rms_norm(k,None,1e-6); mx.eval(q,k,v)
    o, st = gd.gated_delta_update(q,k,v,a,b,m.A_log,m.dt_bias,None,None,use_kernel=True); mx.eval(o,st)
    zz = z.reshape(1,R,-1,m.head_v_dim); no = m.norm(o, zz).reshape(1,R,-1); mx.eval(no)
    r = {
      'in_proj_qkv': t(lambda: m.in_proj_qkv(x)), 'in_proj_z': t(lambda: m.in_proj_z(x)),
      'in_proj_a_b': t(lambda: (m.in_proj_b(x), m.in_proj_a(x))),
      'conv1d_silu': t(lambda: nn.silu(m.conv1d(ci))),
      'delta_update': t(lambda: gd.gated_delta_update(q,k,v,a,b,m.A_log,m.dt_bias,None,None,use_kernel=True)),
      'delta_update_state_in': t(lambda: gd.gated_delta_update(q,k,v,a,b,m.A_log,m.dt_bias,st,None,use_kernel=True)),
      'norm': t(lambda: m.norm(o, zz)), 'out_proj': t(lambda: m.out_proj(no)),
      'whole_module': t(lambda: m(x, None, None)),
      'dtypes': str((qkv.dtype, o.dtype, st.dtype, no.dtype)), 'shapes': str((qkv.shape, q.shape, v.shape)),
    }
    out[li]=r; print(li, json.dumps(r), flush=True)
json.dump(out, open('benchmarks/perf/2026-11-30/prefill-profile/qwen36-deltanet-parts.json','w'), indent=1)
