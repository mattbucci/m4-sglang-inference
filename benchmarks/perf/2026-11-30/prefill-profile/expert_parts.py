"""One qwen36 MoE block by part at 4,096 rows (issue #27). Raw MLX, no server."""
import sys, time, statistics, json
sys.path.insert(0, 'scripts/bench')
import mlx.core as mx, mlx.nn as nn
import mlx_decode_census as census
from mlx_vlm.models import switch_layers as sl
d = census.resolve_model_dir('mlx-community/Qwen3.6-35B-A3B-4bit'); eng = census.Engine(d)
def t(fn, n=7):
    mx.eval(fn()); xs=[]
    for _ in range(n):
        t0=time.perf_counter(); mx.eval(fn()); xs.append(time.perf_counter()-t0)
    return round(statistics.median(xs)*1e3, 2)
R=4096; out={}
for li in (0, 20):
    m = eng.layers[li].mlp
    sw = m.switch_mlp
    x = mx.random.normal((1,R,2048)).astype(mx.bfloat16); mx.eval(x)
    def route():
        g = mx.softmax(m.gate(x), axis=-1, precise=True)
        inds = mx.argpartition(g, kth=-m.top_k, axis=-1)[..., -m.top_k:]
        sc = mx.take_along_axis(g, inds, axis=-1)
        return inds, sc / sc.sum(axis=-1, keepdims=True)
    inds, sc = route(); mx.eval(inds, sc)
    xe = mx.expand_dims(x, (-2, -3))
    xs_, idx, inv = sl._gather_sort(xe, inds); mx.eval(xs_, idx, inv)
    up = sw.up_proj(xs_, idx, sorted_indices=True); gt = sw.gate_proj(xs_, idx, sorted_indices=True); mx.eval(up, gt)
    act = sw.activation(up, gt); mx.eval(act)
    dn = sw.down_proj(act, idx, sorted_indices=True); mx.eval(dn)
    y = sl._scatter_unsort(dn, inv, inds.shape).squeeze(-2); mx.eval(y)
    # the same rows through a plain quantized matmul of one expert's shape, as the rate reference
    q_up = nn.QuantizedLinear(2048, 512, bias=False, group_size=sw.up_proj.group_size, bits=sw.up_proj.bits)
    q_dn = nn.QuantizedLinear(512, 2048, bias=False, group_size=sw.down_proj.group_size, bits=sw.down_proj.bits)
    xf = xs_.reshape(-1, 2048); af = act.reshape(-1, 512); mx.eval(xf, af, q_up.parameters(), q_dn.parameters())
    counts = mx.zeros((m.num_experts,), dtype=mx.int32).at[inds.flatten()].add(1); mx.eval(counts)
    r = {
      'router_gate_linear': t(lambda: m.gate(x)),
      'route_softmax_topk': t(route),
      'gather_sort': t(lambda: sl._gather_sort(xe, inds)),
      'up_proj': t(lambda: sw.up_proj(xs_, idx, sorted_indices=True)),
      'gate_proj': t(lambda: sw.gate_proj(xs_, idx, sorted_indices=True)),
      'up_proj_unsorted_flag': t(lambda: sw.up_proj(xs_, idx, sorted_indices=False)),
      'swiglu': t(lambda: sw.activation(up, gt)),
      'down_proj': t(lambda: sw.down_proj(act, idx, sorted_indices=True)),
      'unsort': t(lambda: sl._scatter_unsort(dn, inv, inds.shape)),
      'weighted_sum': t(lambda: (y * sc[..., None]).sum(axis=-2)),
      'switch_mlp_whole': t(lambda: sw(x, inds)),
      'shared_expert': t(lambda: m.shared_expert(x)),
      'shared_gate': t(lambda: mx.sigmoid(m.shared_expert_gate(x))),
      'whole_module': t(lambda: m(x)),
      'ref_plain_qmm_up_32768_rows': t(lambda: q_up(xf)),
      'ref_plain_qmm_down_32768_rows': t(lambda: q_dn(af)),
      'bits_group': str((sw.up_proj.bits, sw.up_proj.group_size, getattr(m.gate, 'bits', None), getattr(m.shared_expert.up_proj, 'bits', None))),
      'experts_used': int((counts > 0).sum().item()), 'max_rows_one_expert': int(counts.max().item()),
      'dtypes': str((up.dtype, act.dtype, dn.dtype, sc.dtype)),
    }
    out[li]=r; print(li, json.dumps(r), flush=True)
json.dump(out, open('benchmarks/perf/2026-11-30/prefill-profile/qwen36-expert-parts.json','w'), indent=1)
