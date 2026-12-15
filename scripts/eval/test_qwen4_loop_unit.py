#!/usr/bin/env python3
"""Unit test for patch 082 (looped Qwen4). A tiny random Qwen4 from mlx-lm's classes and
a matching random loop adapter; the published bundles are parsed when on disk. No server.

  1. With every gate at zero the extra passes recompute the first pass, so T = 2 gives
     the unlooped model's logits bit for bit.
  2. With random gates, a whole-sequence forward equals chunked prefill plus one-token
     decode: each extra pass keeps its own caches.
  3. make_cache appends (T - 1) * core entries after the layers' own.
  4. The published mlx/default_t2 and default_t3 bundles load (~/AI/models/looped-qwen4).

  python scripts/eval/test_qwen4_loop_unit.py   (sglang-100-qwen4 env)
"""
import os
import sys

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen4_loop  # noqa: E402

fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    detail = "" if cond else str(detail)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qwen4_tiny_config import CFG  # noqa: E402

import importlib.util  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.qwen4_exp") is None:
    print("SKIP: this env's mlx-lm has no qwen4_exp (run in sglang-100-qwen4)")
    raise SystemExit(0)

from mlx_lm.models.qwen4_exp.config import ModelArgs  # noqa: E402
from mlx_lm.models.qwen4_exp.model import Model  # noqa: E402


def tiny_model(seed):
    mx.random.seed(seed)
    m = Model(ModelArgs.from_dict(CFG))
    m.load_weights([(k, mx.random.normal(v.shape) * 0.05) for k, v in tree_flatten(m.parameters())])
    mx.eval(m.parameters())
    return m


HC, D = CFG["text_config"]["hc_count"], CFG["text_config"]["hidden_size"]
META = {"format": qwen4_loop.FORMAT, "core_start": 2, "core_end": 4, "hc_count": HC, "hidden_size": D,
        "mixer_layers": [3], "mixer_source": "core_exit", "s_hat_mode": "rms_match", "delta_rms_match": True}


def adapter(T, zero, seed=1):
    mx.random.seed(seed)
    r = lambda *s: mx.random.normal(s) * 0.3  # noqa: E731
    w = {"workspace_entry.norm_s.weight": r(HC, D), "workspace_entry.norm_a.weight": r(HC, D),
         "workspace_entry.entry_a_t": r(2 * HC * D, 8).astype(mx.bfloat16),
         "workspace_entry.entry_b_t": r(8, HC * D).astype(mx.bfloat16),
         "mixer.3.norm.weight": r(HC, D), "mixer.3.mix_a_t": r(HC * D, 8).astype(mx.bfloat16),
         "mixer.3.mix_b_t": r(8, HC * D).astype(mx.bfloat16)}
    for p in range(1, T):
        g = (lambda: mx.zeros((HC, D))) if zero else (lambda: r(HC, D))  # noqa: E731
        w[f"pass.{p}.workspace_entry.gs_tanh"] = g()
        w[f"pass.{p}.workspace_entry.gm"] = g()
        w[f"pass.{p}.mixer.3.gamma"] = g()
        w[f"pass.{p}.mixer.3.one_plus_dkappa"] = 1.0 + g()
    return qwen4_loop.Qwen4LoopAdapter(w, dict(META, num_passes=T))


ids = mx.array([[(17 * i + 3) % 480 + 1 for i in range(29)]])

print("1. zero gates")
plain = tiny_model(0)
ref = plain(ids, cache=plain.make_cache())
looped = tiny_model(0)
qwen4_loop.install(looped, adapter(2, zero=True))
out = looped(ids, cache=looped.make_cache())
check("T = 2 with zero gates equals the unlooped logits", bool(mx.array_equal(ref, out)),
      float(mx.abs(ref - out).max()))
nonzero = tiny_model(0)
qwen4_loop.install(nonzero, adapter(2, zero=False))
out2 = nonzero(ids, cache=nonzero.make_cache())
check("random gates move the logits", float(mx.abs(ref - out2).max()) > 1e-3)

print("2. caches")
m3 = tiny_model(0)
qwen4_loop.install(m3, adapter(3, zero=False))
full = m3(ids, cache=m3.make_cache())[0]
cache = m3.make_cache()
check("make_cache: 4 layers + 2 extra passes x 2 core layers", len(cache) == 4 + 2 * 2, len(cache))
parts = [m3(ids[:, :20], cache=cache)[0]]
for t in range(20, ids.shape[1]):
    parts.append(m3(ids[:, t : t + 1], cache=cache)[0])
inc = mx.concatenate(parts, axis=0)
diff = float(mx.abs(inc - full).max())
check("whole-sequence forward = prefill + one-token decode (T = 3)", diff < 2e-3, diff)

print("3. published bundles")
root = os.path.expanduser("~/AI/models/looped-qwen4/mlx")
for v, T in (("default_t2", 2), ("default_t3", 3)):
    path = os.path.join(root, v)
    if not os.path.isdir(path):
        print(f"  [SKIP] {v} not on disk")
        continue
    a = qwen4_loop.Qwen4LoopAdapter.load(path)
    check(f"{v}: {T} passes, core 12..27, mixers 15/19/23/27, every gate present",
          a.num_passes == T and (a.core_start, a.core_end) == (12, 28)
          and a.mixer_layers == frozenset({15, 19, 23, 27}) and len(a.gates) == (T - 1) * (2 + 2 * 4))
    x = mx.random.normal((1, 3, a.hc * a.d)).astype(mx.bfloat16)
    e = a.entry(1, x, x * 1.1)
    mixed = a.mix(T - 1, 15, x, x)
    check(f"{v}: entry and mixer keep shape and dtype, finite",
          e.shape == x.shape and e.dtype == x.dtype and mixed.shape == x.shape
          and bool(mx.isfinite(e.astype(mx.float32)).all()))

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
