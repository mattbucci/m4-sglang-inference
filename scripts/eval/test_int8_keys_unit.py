#!/usr/bin/env python3
"""Change 103: one-row attention over an int8 copy of a deep cache's keys (int8_keys.py). No server.

1. the kernel against MLX's SDPA over the same rounded keys, with and without sinks, on lengths that leave a tail
2. the copy follows write_token, a rollback by offset, and growth; every other write drops it
3. the attention wrapper takes it past MIN_KEYS with the switch on, keeps MLX's path below and with it off
"""
import os
import sys

import mlx.core as mx
import mlx.nn as nn

try:
    from sglang.srt.hardware_backend.mlx import int8_keys
except ImportError as e:
    print(f"SKIP {e}")
    sys.exit(0)
from sglang.srt.hardware_backend.mlx.kv_cache import attention_wrapper as aw
from sglang.srt.hardware_backend.mlx.kv_cache.attention_kv_cache import ContiguousAttentionKVCache

HQ, HKV, D = 32, 4, 128
SCALE = D**-0.5
fails = 0


def check(name, ok, note=""):
    global fails
    fails += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {name} {note}")


def rnd(*shape, scale=1.0):
    return (mx.random.normal(shape) * scale).astype(mx.bfloat16)


def gap(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return (mx.abs(a - b).max() / mx.abs(b).max()).item()


def rounded(copy, n):
    return copy.rows[:, :, :n].astype(mx.float32) / 127 * copy.span[None, :, None, :]


def reference(q, keys, values, sinks=None):
    kw = {} if sinks is None else {"sinks": sinks.astype(mx.float32)}
    return mx.fast.scaled_dot_product_attention(
        q.astype(mx.float32), keys.astype(mx.float32), values.astype(mx.float32), scale=SCALE, **kw)


def filled(n, cap):
    c = ContiguousAttentionKVCache(max_seq_len=cap)
    c.update_and_fetch(rnd(1, HKV, n, D, scale=1.5), rnd(1, HKV, n, D))
    return c


mx.random.seed(0)
print("1. kernel")
for n, cap in ((32768, 40000), (33001, 33001), (70003, 80000), (131071, 131200)):
    c, q = filled(n, cap), rnd(1, HQ, 1, D, scale=2.0)
    copy = c.int8_keys()
    for sinks in (None, mx.random.normal((HQ,)) * 4 + 8):
        out = int8_keys.one_row_attention(q, copy, c.values, n, scale=SCALE, sinks=sinks)
        g = gap(out, reference(q, rounded(copy, n), c.values[:, :, :n], sinks))
        check(f"{n} keys of {cap}, {int8_keys.blocks_for(n)} blocks, sinks {sinks is not None}", g < 1e-2, f"gap {g:.1e}")
worst = mx.abs(rounded(copy, n) - c.keys[:, :, :n].astype(mx.float32)).max(axis=2)[0]
check("a key is rounded to half a step", bool((worst <= copy.span / 127 * 0.51).all()))

print("2. the copy follows the cache")
n = 33000
c = filled(n, 33100)
c.int8_keys()
for _ in range(40):
    c.write_token(rnd(1, HKV, 1, D), rnd(1, HKV, 1, D))
c.offset -= 3  # an overlapped step taken back
for _ in range(5):
    c.write_token(rnd(1, HKV, 1, D), rnd(1, HKV, 1, D))
step = (c.keys8.span / 127)[None, :, None, :]
check("rows written after the build, over a rollback", bool(
    (mx.abs(rounded(c.keys8, c.offset) - c.keys[:, :, : c.offset].astype(mx.float32)) <= step * 0.51).all()))
c.write_token(mx.full((1, HKV, 1, D), 1e4, dtype=mx.bfloat16), rnd(1, HKV, 1, D))
check("a key past the range clips", bool((c.keys8.rows[:, :, c.offset - 1] == 127).all()))
c.update_and_fetch(rnd(1, HKV, 2, D), rnd(1, HKV, 2, D))
check("a chunk write drops it", c.keys8 is None)
c.int8_keys()
while c.max_seq_len == 33100:
    c.write_token(rnd(1, HKV, 1, D), rnd(1, HKV, 1, D))
check("growth drops it", c.keys8 is None)
check("and it is rebuilt at the new size", c.int8_keys().rows.shape == c.keys.shape)
c.reset()
check("reset drops it", c.keys8 is None)

print("3. wrapper")


class Attn(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_heads, self.n_kv_heads, self.scale, self.head_dim = HQ, HKV, SCALE, D
        self.q_proj = nn.Linear(256, HQ * D, bias=False)
        self.k_proj = nn.Linear(256, HKV * D, bias=False)
        self.v_proj = nn.Linear(256, HKV * D, bias=False)
        self.o_proj = nn.Linear(HQ * D, 256, bias=False)
        self.softmax_offset = mx.random.normal((HQ,))
        self.rope = None
        self.set_dtype(mx.bfloat16)


inner = Attn()
calls = []
real = int8_keys.one_row_attention
int8_keys.one_row_attention = lambda *a, **k: calls.append(1) or real(*a, **k)


def run(on, lens):
    os.environ["SGLANG_MLX_INT8_KEYS"] = "1" if on else "0"
    wrapper = aw.MLXAttentionWrapper(inner, 0)
    mx.random.seed(5)
    caches = [filled(n, n + 8) for n in lens]
    outs = []
    calls.clear()
    for _ in range(3):
        aw.set_context(aw.BatchedDecodeContext(batch_size=len(lens), seq_lens=[c.offset for c in caches],
                                               attention_layer_caches=[caches]))
        outs.append(wrapper(rnd(len(lens), 1, 256)))
        aw.clear_context()
    mx.eval(outs)
    return mx.stack(outs), len(calls)


for lens in ([33000], [33000, 40000]):
    (a, na), (b, nb) = run(True, lens), run(False, lens)
    check(f"{len(lens)} request(s) past MIN_KEYS take the kernel", na == 3 * len(lens) and nb == 0, f"{na} calls")
    check("  and match MLX's path to the rounding of the keys", gap(a, b) < 0.05, f"gap {gap(a, b):.1e}")
for lens in ([2000], [2000, 40000]):
    (a, na), (b, _) = run(True, lens), run(False, lens)
    check(f"lengths {lens}: MLX's path, same bits", na == 0 and bool((a == b).all()))
os.environ["SGLANG_MLX_INT8_KEYS"] = "1"
check("a sliding-window layer never takes it", not aw.MLXAttentionWrapper(inner, 0, window_size=513)._int8_keys)
print("ALL PASS" if not fails else f"{fails} FAILED")
sys.exit(bool(fails))
