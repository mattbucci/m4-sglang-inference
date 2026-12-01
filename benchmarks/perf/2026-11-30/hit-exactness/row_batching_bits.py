"""Are MLX's quantized matmul and SDPA bitwise invariant to how rows are batched?"""
import mlx.core as mx, mlx.nn as nn
mx.random.seed(0)
def same(a, b):
    a, b = a.astype(mx.float32), b.astype(mx.float32)
    return int(mx.sum(a != b).item()), a.size
for din, dout, bits in ((2048, 2048, 4), (2048, 8192, 4), (5120, 5120, 4), (2048, 512, 8)):
    lin = nn.QuantizedLinear.from_linear(nn.Linear(din, dout, bias=False), group_size=64, bits=bits)
    x = mx.random.normal((1, 4096, din)).astype(mx.bfloat16)
    full = lin(x); mx.eval(full)
    for rows in (1, 2, 3, 7, 63, 64, 65, 1000, 1024, 2048, 3000):
        parts = mx.concatenate([lin(x[:, i:i + rows]) for i in range(0, 4096 if rows > 60 else rows * 40, rows)], axis=1)
        d, n = same(full[:, :parts.shape[1]], parts)
        if d: print(f"qlinear {din}x{dout} {bits}b rows={rows}: {d}/{n} differ")
    print(f"qlinear {din}x{dout} {bits}b done")
# dense bf16 matmul
w = mx.random.normal((2048, 2048)).astype(mx.bfloat16); x = mx.random.normal((1, 4096, 2048)).astype(mx.bfloat16)
full = x @ w
for rows in (1, 3, 64, 1000, 1024):
    parts = mx.concatenate([x[:, i:i + rows] @ w for i in range(0, 4096 if rows > 60 else rows * 40, rows)], axis=1)
    d, n = same(full[:, :parts.shape[1]], parts)
    print(f"dense bf16 matmul rows={rows}: {d}/{n} differ")
# SDPA: queries chunked against the same keys
H, D, T = 16, 128, 3072
q = mx.random.normal((1, H, T, D)).astype(mx.bfloat16); k = mx.random.normal((1, H, T, D)).astype(mx.bfloat16); v = mx.random.normal((1, H, T, D)).astype(mx.bfloat16)
def causal(t0, t1):
    i = mx.arange(t0, t1)[:, None]; j = mx.arange(0, t1)[None]
    return mx.where(j <= i, 0.0, -mx.inf).astype(mx.bfloat16)
full = mx.fast.scaled_dot_product_attention(q, k, v, scale=D ** -0.5, mask=causal(0, T)); mx.eval(full)
for step in (1024, 1000, 512):
    outs = [mx.fast.scaled_dot_product_attention(q[:, :, a:a + step], k[:, :, :a + step], v[:, :, :a + step], scale=D ** -0.5, mask=causal(a, min(a + step, T))) for a in range(0, T, step)]
    d, n = same(full, mx.concatenate(outs, axis=2)); print(f"sdpa chunk={step}: {d}/{n} differ")
last = mx.fast.scaled_dot_product_attention(q[:, :, -1:], k, v, scale=D ** -0.5)
d, n = same(full[:, :, -1:], last); print(f"sdpa one-row unmasked vs full masked: {d}/{n} differ")
