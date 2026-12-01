import mlx.core as mx, mlx.nn as nn
mx.random.seed(0)
for din, dout, bits in ((2048, 2048, 4), (2048, 8192, 4), (5120, 5120, 4), (2048, 512, 8), (2048, 248320, 4)):
    lin = nn.QuantizedLinear.from_linear(nn.Linear(din, dout, bias=False), group_size=64, bits=bits)
    N = 2048 if dout < 100000 else 96
    x = mx.random.normal((1, N, din)).astype(mx.bfloat16)
    full = lin(x).astype(mx.float32); mx.eval(full)
    cls = []
    for rows in list(range(1, 40)) + [48, 63, 64, 65, 96, 127, 128, 129, 255, 256, 257, 511, 512, 513, 1000, 1024]:
        if rows > N: break
        part = lin(x[:, :rows]).astype(mx.float32)
        frac = mx.mean(part != full[:, :rows]).item()
        cls.append((rows, round(frac, 4)))
    # also: row position dependence at fixed count
    off = lin(x[:, 5:5 + 300]).astype(mx.float32) if N >= 400 else None
    posdep = None if off is None else mx.mean(off != full[:, 5:305]).item()
    print(din, dout, bits, "frac differing from full by row count:", cls, "offset slice of 300:", posdep, flush=True)
