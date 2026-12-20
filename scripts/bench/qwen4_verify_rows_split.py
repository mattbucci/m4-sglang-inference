#!/usr/bin/env python3
"""Is a Qwen4 verify forward of R rows paced by the host or the GPU? (issue #70). Raw MLX.

With the preset's decode kernels on, after a prefill, forwards of R = 1..4 rows run
    sync       built, evaluated and read back one at a time (as a drafting forward runs);
    pipelined  each built while the previous runs (inputs do not depend on outputs);
    delayed    pipelined with a fixed host spin before each build: if the wall time
               grows by the spin, the host paces the forward, else the GPU does.
Also the graph's primitive count and its build time. The caches move back after each
forward so the depth stays put.

    python scripts/bench/qwen4_verify_rows_split.py --out <json>   (sglang-100-qwen4 env)
"""
import argparse
import collections
import json
import os
import re
import statistics
import sys
import tempfile
import time

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_decode_census as census  # noqa: E402

FUSIONS = "moe_router,decode_linears,qwen4_hc,qwen4_gdn,qwen4_moe,qwen4_qsa"


def med(xs):
    return round(statistics.median(xs), 3)


def primitives(out):
    counts = collections.Counter()
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "g.dot")
        mx.export_to_dot(path, out)
        for line in open(path):
            m = re.search(r'label\s*=\s*"?([A-Za-z_][A-Za-z0-9_]*)', line)
            if m and "->" not in line:
                counts[m.group(1)] += 1
    return sum(counts.values()), dict(counts.most_common(12))


def spin(ms):
    end = time.perf_counter() + ms / 1e3
    while time.perf_counter() < end:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--depth", type=int, default=1024)
    ap.add_argument("--fuse", default=FUSIONS)
    ap.add_argument("--rows", default="1,2,3,4")
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--delay-ms", type=float, default=4.0)
    ap.add_argument("--hc-rows", type=int, default=0, help="qwen4_hc_kernels.MAX_ROWS (0 keeps it)")
    ap.add_argument("--linear-rows", type=int, default=0, help="fold linear groups up to this many rows")
    ap.add_argument("--verify-kernels", default="",
                    help="SGLANG_MLX_QWEN4_VERIFY_KERNELS: verify rows through these kernels (gdn, hc)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.verify_kernels:
        from sglang.srt.hardware_backend.mlx import qwen4_gdn_kernels, qwen4_hc_kernels

        qwen4_gdn_kernels.VERIFY_ROWS = "gdn" in a.verify_kernels.split(",")
        qwen4_hc_kernels.VERIFY_ROWS = "hc" in a.verify_kernels.split(",")
    mx.set_cache_limit(4 << 30)
    if a.hc_rows:
        from sglang.srt.hardware_backend.mlx import qwen4_hc_kernels

        qwen4_hc_kernels.MAX_ROWS = a.hc_rows
    if a.linear_rows:
        from sglang.srt.hardware_backend.mlx import fused_linears

        stock = fused_linears.fused_decode_linears

        def folded(linears, x, _stock=stock):
            if x.ndim == 3 and 1 < x.shape[1] <= a.linear_rows:
                # The fold reads rows through one quantized matmul: present them as the one row it checks.
                b, r, d = x.shape
                out = _stock(linears, x.reshape(b * r, 1, d))
                return None if out is None else tuple(o.reshape(b, r, -1) for o in out)
            return _stock(linears, x)

        fused_linears.fused_decode_linears = folded
    model_dir = census.resolve_model_dir(a.model)
    eng = census.Engine(model_dir)
    census.install_fusions(eng.model, [f for f in a.fuse.split(",") if f])
    ids = census.prompt_ids(model_dir, a.depth + 64)
    eng.prefill(ids[: a.depth], 1024)
    res = {"depth": a.depth, "fusions": a.fuse, "hc_rows": a.hc_rows, "linear_rows": a.linear_rows, "rows": {}}

    from sglang.srt.hardware_backend.mlx.gqa_shared_attention import verify_rows

    def forward(r):
        # Writes r rows, then the attention offsets go back r rows; GDN state drifts, which
        # changes no timing. Built as the server builds a verify forward.
        x = mx.array([ids[a.depth : a.depth + r]], dtype=mx.int32)
        t0 = time.perf_counter()
        with verify_rows():
            out = mx.argmax(eng.logits(x)[0], axis=-1)
        build = time.perf_counter() - t0
        for c in eng.cache:
            for e in getattr(c, "caches", (c,)):
                if isinstance(getattr(e, "offset", None), int) and getattr(e, "keys", None) is not None:
                    e.offset -= r
        return out, build

    for r in [int(v) for v in a.rows.split(",")]:
        # The kernels check their first launch of a shape by evaluating it: count the second.
        mx.eval(forward(r)[0])
        out, _ = forward(r)
        n_prims, top = primitives(out)
        mx.eval(out)
        sync, builds = [], []
        for _ in range(a.n):
            t0 = time.perf_counter()
            out, b = forward(r)
            out.tolist()
            sync.append((time.perf_counter() - t0) * 1e3)
            builds.append(b * 1e3)
        row = {"primitives": n_prims, "top": top, "sync_ms": med(sync), "build_ms": med(builds)}
        for delay in (0.0, a.delay_ms):
            prev, _ = forward(r)
            mx.async_eval(prev)
            walls = []
            for _ in range(a.n):
                t0 = time.perf_counter()
                spin(delay)
                nxt, _ = forward(r)
                mx.async_eval(nxt)
                prev.tolist()
                walls.append((time.perf_counter() - t0) * 1e3)
                prev = nxt
            mx.eval(prev)
            row["pipelined_ms" if delay == 0 else f"delayed_{delay:g}ms"] = med(walls)
        res["rows"][str(r)] = row
        print(f"rows {r}: {n_prims} primitives, build {row['build_ms']:.2f} ms, sync {row['sync_ms']:.2f}, "
              f"pipelined {row['pipelined_ms']:.2f}, +{a.delay_ms:g} ms spin {row[f'delayed_{a.delay_ms:g}ms']:.2f}",
              flush=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
