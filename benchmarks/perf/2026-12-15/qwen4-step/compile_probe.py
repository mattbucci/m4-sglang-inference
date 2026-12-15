#!/usr/bin/env python3
"""Does mx.compile on Qwen4's pure blocks return host time? Raw MLX, one process.

The folded step is still bound by the host: about 3.5 ms building the graph in Python and 10 ms in
mx.async_eval. A GatedResidual and an MoE block are pure functions of their input, so on a decode row
their forward can run as a compiled trace: no Python per primitive, and MLX's own fusion of the
elementwise ops in between. Arms, each re-prefilled, the host split of host_split.py per arm:

  base       the folds of patch 086 (and whatever MLX_MAX_* is in the environment)
  residual   + every GatedResidual with inject gates through mx.compile on a decode row
  moe        + every SparseMoeBlock
  both

  MLX_MAX_MB_PER_BUFFER=200 python compile_probe.py [--arms base,residual,moe,both,both,moe,residual,base]
  (sglang-100-qwen4 env, repo root as the working directory)
"""
import argparse, json, os, statistics, sys, time
sys.path.insert(0, "scripts/bench")
import mlx.core as mx
import mlx_decode_census as c

ap = argparse.ArgumentParser()
ap.add_argument("--arms", default="base,residual,moe,both,both,moe,residual,base")
ap.add_argument("--depth", type=int, default=24)
ap.add_argument("--steps", type=int, default=200)
ap.add_argument("--out", default="")
a = ap.parse_args()
mx.set_cache_limit(4 * 2**30)
d = c.resolve_model_dir("mlx-community/Qwen4-35B-A3B-4bit")
eng = c.Engine(d)
c.install_fusions(eng.model, ["moe_router", "qwen4_step", "decode_linears"])
ids = c.prompt_ids(d, a.depth)


class Compiled:
    """A decode row goes through a compiled trace of the module's own forward; anything else, and
    everything while the arm is off, through the forward itself."""

    on = False

    def __init__(self, inner):
        self.inner = inner
        self.fn = mx.compile(lambda x: inner(x))

    def __call__(self, x, *args, **kw):
        if type(self).on and not args and not kw and x.ndim == 3 and x.shape[0] == 1 and x.shape[1] == 1:
            return self.fn(x)
        return self.inner(x, *args, **kw)

    def __getattr__(self, name):
        return getattr(self.inner, name)


class CompiledResidual(Compiled):
    on = False


class CompiledMoe(Compiled):
    on = False


for layer in eng.layers:
    for attr in ("attn_hyper_connection", "mlp_hyper_connection"):
        object.__setattr__(layer, attr, CompiledResidual(getattr(layer, attr)))
    object.__setattr__(layer, "mlp", CompiledMoe(layer.mlp))


def split(steps):
    eng.prefill(ids, 2048)
    y = mx.array([ids[-1]], dtype=mx.int32)
    y, _ = c.loop_pipelined(eng.step_full, y, 32)
    nxt = eng.step_full(y)
    mx.async_eval(nxt)
    build, submit, wait, total, toks = [], [], [], [], []
    for _ in range(steps):
        t0 = time.perf_counter()
        ahead = eng.step_full(nxt)
        t1 = time.perf_counter()
        mx.async_eval(ahead)
        t2 = time.perf_counter()
        toks.append(nxt.item())
        t3 = time.perf_counter()
        build.append((t1 - t0) * 1e3); submit.append((t2 - t1) * 1e3); wait.append((t3 - t2) * 1e3); total.append((t3 - t0) * 1e3)
        nxt = ahead
    mx.eval(nxt)
    med = lambda xs: round(statistics.median(xs), 3)
    return {"build_ms": med(build), "async_eval_ms": med(submit), "wait_ms": med(wait), "step_ms": med(total)}, toks


ref = None
for arm in a.arms.split(","):
    CompiledResidual.on = arm in ("residual", "both")
    CompiledMoe.on = arm in ("moe", "both")
    row, toks = split(a.steps)
    if ref is None:
        ref = toks
    row.update(arm=arm, depth=a.depth, same_greedy_tokens_as_first_arm=sum(x == y for x, y in zip(toks, ref)),
               steps=a.steps, mlx_env=" ".join(f"{k}={v}" for k, v in sorted(os.environ.items()) if k.startswith("MLX_MAX_")))
    print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "a") as fh:
            fh.write(json.dumps(row) + "\n")
