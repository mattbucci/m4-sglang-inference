#!/usr/bin/env python3
"""CPU unit tests for batched native-cache decode on Inkling 2 (issue #43).

A tiny looped Inkling model (the LoopCD test's config: 8 layers, core 3..5 x 3
passes, window 8, two global layers) in float32. Requests prefill on their own
cache lists, join a NativeBatch, and decode together; every step's logits must
match the same request decoded alone:

  * three prompts of different lengths (inside and past the window);
  * a request leaving mid-run and another joining later;
  * a request extracted from the batch decoding on alone;
  * greedy streams equal to solo greedy streams over 12 steps.

Run in the inkling env (mlx-lm with inkling2).
"""
from __future__ import annotations

import copy
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "components", "sglang", "python"))

import mlx.core as mx  # noqa: E402
import importlib.util  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.inkling2") is None:
    print("SKIP: this env's mlx-lm has no inkling2 (run in sglang-100-inkling)")
    raise SystemExit(0)

from mlx_lm.models import inkling2  # noqa: E402

from sglang.srt.hardware_backend.mlx.inkling2_batch import NativeBatch  # noqa: E402

TEXT = {
    "hidden_size": 64, "num_hidden_layers": 8, "vocab_size": 128, "unpadded_vocab_size": 120,
    "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16, "swa_num_attention_heads": 4,
    "swa_num_key_value_heads": 2, "swa_head_dim": 16, "sliding_window_size": 8,
    "local_layer_ids": [0, 1, 2, 3, 4, 6], "d_rel": 4, "rel_extent": 8, "log_scaling_n_floor": 4,
    "log_scaling_alpha": 0.1, "rms_norm_eps": 1e-6, "qk_l2_clip_threshold": 3.0, "rel_l2_clip_threshold": 2.0,
    "sconv_kernel_size": 4, "n_layers_per_attn_res_block": 3, "n_routed_experts": 4, "num_experts_per_tok": 2,
    "intermediate_size": 64, "mlp_gate_softcap": 4.0, "mlp_up_softcap": 25.0, "route_scale": 2.0,
    "final_logit_softcapping": 30.0,
    "loop_config": {"core_start": 3, "core_end": 6, "num_passes": 3, "gate_rank": 8, "is_varloop": False},
}
TOL = 1e-4

fails: list[str] = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def build():
    model = inkling2.Model(inkling2.ModelArgs.from_dict({"model_type": "inkling2_loop", "text_config": TEXT}))
    mx.eval(model.parameters())
    return model


def prefill(model, prompt):
    cache = model.make_cache()
    out = model(mx.array([prompt], dtype=mx.int32), cache=cache)
    mx.eval(out)
    return cache, int(mx.argmax(out[0, -1]))


def solo_stream(model, prompt, steps):
    """Greedy logits and tokens decoding the prompt alone."""
    cache, tok = prefill(model, prompt)
    logits, toks = [], [tok]
    for _ in range(steps):
        out = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        mx.eval(out)
        logits.append(out[0, -1])
        tok = int(mx.argmax(out[0, -1]))
        toks.append(tok)
    return logits, toks


def err(a, b):
    return float(mx.max(mx.abs(a - b)))


def kernel_section():
    """batched_decode_attention against mlx-lm's float32 reference on a
    batched full-attention visit: per-row left padding, bf16, depths on both
    sides of the deep-block threshold."""
    from mlx_lm.models.inkling2.layers import _attention_reference

    from sglang.srt.hardware_backend.mlx.inkling2_verify_attention import (
        batched_decode_attention,
    )

    print("== batched decode attention kernel (GPU)")
    if mx.default_device() != mx.gpu:
        check("GPU available for the kernel section", False)
        return
    mx.random.seed(5)
    hq, hkv, d, r = 12, 4, 128, 64
    for s, lens in ((300, (300, 120, 7)), (5000, (5000, 2048, 4999, 1)), (9000, (9000, 8192, 300))):
        b = len(lens)
        q = mx.random.normal((b, hq, 1, d)).astype(mx.bfloat16) * 0.3
        k = mx.random.normal((b, hkv, s, d)).astype(mx.bfloat16) * 0.3
        v = mx.random.normal((b, hkv, s, d)).astype(mx.bfloat16)
        rel = (mx.random.normal((b, 1, hq, r)) * 0.5).astype(mx.bfloat16)
        sink = (mx.random.normal((b, 1, hq)) * 0.5).astype(mx.bfloat16)
        offsets = mx.array(lens, dtype=mx.int32)
        got = batched_decode_attention(q, k, v, rel, sink, scale=d**-0.5, offsets=offsets)
        qpos = offsets[:, None] - 1
        kpos = (offsets - s)[:, None] + mx.arange(s)
        ref = _attention_reference(
            q, k, v, rel, sink, scale=d**-0.5, window=0,
            query_positions=qpos, key_positions=kpos,
        )
        ok = got is not None
        e = err(got.transpose(0, 2, 1, 3).astype(mx.float32), ref.astype(mx.float32)) if ok else None
        check(f"S={s}, rows {lens}: matches the float32 reference", ok and e < 2e-2, e)
        # A row alone through the same kernel gives the same output (no
        # dependence on the other rows).
        solo = batched_decode_attention(
            q[1:2], k[1:2], v[1:2], rel[1:2], sink[1:2], scale=d**-0.5, offsets=offsets[1:2]
        )
        same = solo is not None and bool(mx.array_equal(solo[0], got[1]))
        check(f"S={s}: row 1 alone is bit-identical", same)
    q = mx.zeros((2, hq, 1, d), dtype=mx.float32)
    check("float32 declined", batched_decode_attention(
        q, q[:, :hkv], q[:, :hkv], mx.zeros((2, 1, hq, r)), mx.zeros((2, 1, hq)),
        scale=1.0, offsets=mx.array([1, 1]),
    ) is None)


def patched_model_section():
    """A bf16 tiny Inkling with the verify-attention patch: batched decode
    through the kernel on global visits matches each request decoded alone."""
    from mlx.utils import tree_map

    from sglang.srt.hardware_backend.mlx.inkling2_verify_attention import (
        patch_inkling2_attention,
    )

    print("== patched bf16 model, batched vs solo (GPU)")
    if mx.default_device() != mx.gpu:
        return
    mx.random.seed(7)
    text = dict(TEXT, hidden_size=256, num_attention_heads=6, num_key_value_heads=2,
                head_dim=128, swa_head_dim=32)
    model = inkling2.Model(inkling2.ModelArgs.from_dict({"model_type": "inkling2_loop", "text_config": text}))
    model.update(tree_map(lambda x: x.astype(mx.bfloat16) if x.dtype == mx.float32 else x, model.parameters()))
    mx.eval(model.parameters())
    patched = patch_inkling2_attention(model)
    check("attention modules patched", patched > 0, patched)
    prompts = [mx.random.randint(0, 120, (n,)).tolist() for n in (40, 9, 23)]
    solo = [solo_stream(model, p, 6) for p in prompts]
    batch = NativeBatch()
    nxt = {}
    for i, p in enumerate(prompts):
        cache, tok = prefill(model, p)
        batch.join(req_id=str(i), cache=cache)
        nxt[str(i)] = tok
    worst = 0.0
    for step in range(6):
        out = batch.step(model, nxt)
        mx.eval(list(out.values()))
        for rid, row in out.items():
            worst = max(worst, err(row.astype(mx.float32), solo[int(rid)][0][step].astype(mx.float32)))
            nxt[rid] = int(mx.argmax(solo[int(rid)][0][step]))  # teacher-force solo's tokens
    # bf16: a batched row rounds differently from a solo one (several-row
    # kernels), so this bounds the gap rather than asking for bit equality.
    check("batched logits within bf16 noise of solo", worst < 0.25, worst)


def runner_section():
    """decode_batch_start / decode_batch_start_chained route a native step of
    several requests through the batch: greedy tokens equal solo decoding; a
    request read back (as a prefix store or a lone step does) leaves the
    batch with its own list; remove_request drops a batched row."""
    from sglang.srt.hardware_backend.mlx.inkling2_batch import NativeCacheMap
    from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner

    print("== runner: batched native decode")
    mx.random.seed(11)
    model = build()
    r = object.__new__(MlxModelRunner)
    r.model = model
    r.disable_radix_cache = True
    r._native_cache_only = True
    r._cache_layout = r._native_cache_layout()
    r._req_token_ids = {}
    r._req_sampling = {}
    r._req_caches = {}
    r._sanitize_nan = False
    r._lookup_rows = 0
    r.is_vlm = False
    r._attention_wrapper_batchable = False
    r._req_pool_idx = {}
    r._req_synced_offset = {}
    os.environ["SGLANG_MLX_INKLING_BATCH"] = "1"
    r._maybe_batch_native_decode()
    check("batching installed", isinstance(r._req_caches, NativeCacheMap) and r._native_batch is not None)

    prompts = {"x": [5, 9, 1, 33, 2], "y": list(range(3, 20)), "z": [7] * 11}
    steps = 6
    solo = {n: solo_stream(model, p, steps)[1] for n, p in prompts.items()}
    for name, p in prompts.items():
        cache, tok = prefill(model, p)
        r._req_caches[name] = cache
        r._req_token_ids[name] = list(p) + [tok]

    def finalize(pending):
        toks = [int(t) for t in pending.lazy_tokens.tolist()]
        for rid, t in zip(pending.req_ids, toks):
            r._req_token_ids[rid].append(t)

    pending = r.decode_batch_start(["y", "x", "z"])
    check("three requests share one batch", sorted(r._native_batch.req_ids) == ["x", "y", "z"])
    chained = r.decode_batch_start_chained(pending)
    finalize(pending)
    finalize(chained)
    for _ in range(steps - 4):
        finalize(r.decode_batch_start(["x", "y", "z"]))
    # x alone for a step: x decodes on its own list, the others stay merged.
    finalize(r.decode_batch_start(["x"]))
    check("a one-request step takes that request out alone",
          sorted(r._native_batch.req_ids) == ["y", "z"])
    finalize(r.decode_batch_start(["y", "z"]))
    for n in "yz":
        got = r._req_token_ids[n][len(prompts[n]):]
        check(f"{n}: greedy tokens equal solo through chaining and regrouping",
              got == solo[n][: len(got)], (got, solo[n]))
    got = r._req_token_ids["x"][len(prompts["x"]):]
    check("x: greedy tokens equal solo", got == solo["x"][: len(got)], (got, solo["x"]))
    cache = r._req_caches["y"]
    check("reading a batched request extracts its own list",
          isinstance(cache, list) and "y" not in r._native_batch and "z" in r._native_batch)
    check("the extracted list counts the request's tokens",
          int(r._first_attention_cache(cache).offset) == len(r._req_token_ids["y"]) - 1)
    r.remove_request("z")
    check("remove_request drops a batched row", "z" not in r._native_batch and "z" not in r._req_caches)
    os.environ.pop("SGLANG_MLX_INKLING_BATCH")


def main():
    mx.random.seed(3)
    model = build()
    prompts = {
        name: mx.random.randint(0, 120, (n,)).tolist()
        for name, n in (("a", 5), ("b", 13), ("c", 21), ("d", 9))
    }
    steps = 12
    solo = {name: solo_stream(model, p, steps) for name, p in prompts.items()}

    print("== three requests together")
    batch = NativeBatch()
    nxt = {}
    for name in "abc":
        cache, tok = prefill(model, prompts[name])
        batch.join(req_id=name, cache=cache)
        nxt[name] = tok
    check("batch holds three rows", len(batch) == 3 and "b" in batch)
    worst = 0.0
    streams = {name: [nxt[name]] for name in "abc"}
    for step in range(steps):
        out = batch.step(model, nxt)
        mx.eval(list(out.values()))
        for name, row in out.items():
            worst = max(worst, err(row, solo[name][0][step]))
            nxt[name] = int(mx.argmax(row))
            streams[name].append(nxt[name])
    check("logits match solo every step", worst < TOL, worst)
    check("greedy streams match solo", all(streams[n] == solo[n][1] for n in "abc"))

    print("== leave, join, extract")
    batch = NativeBatch()
    pos = {}
    nxt = {}
    for name in "ab":
        cache, tok = prefill(model, prompts[name])
        batch.join(req_id=name, cache=cache)
        nxt[name], pos[name] = tok, 0
    worst = 0.0
    extracted = None
    for step in range(steps):
        if step == 3:
            batch.leave("a")
            nxt.pop("a")
        if step == 5:
            cache, tok = prefill(model, prompts["d"])
            batch.join(req_id="d", cache=cache)
            nxt["d"], pos["d"] = tok, 0
        if step == 8:
            extracted = ("b", copy.deepcopy(batch.extract("b")), nxt["b"], pos["b"])
        out = batch.step(model, nxt)
        mx.eval(list(out.values()))
        for name, row in out.items():
            worst = max(worst, err(row, solo[name][0][pos[name]]))
            nxt[name] = int(mx.argmax(row))
            pos[name] += 1
    check("rows match solo across leave and join", worst < TOL, worst)
    check("a left, d joined", batch.req_ids == ["b", "d"])

    name, cache, tok, p = extracted
    worst = 0.0
    for i in range(3):
        out = model(mx.array([[tok]], dtype=mx.int32), cache=cache)
        mx.eval(out)
        worst = max(worst, err(out[0, -1], solo[name][0][p + i]))
        tok = int(mx.argmax(out[0, -1]))
    check("an extracted row decodes on alone", worst < TOL, worst)

    print("== errors")
    try:
        batch.join(req_id="b", cache=prefill(model, prompts["b"])[0])
        check("double join rejected", False)
    except ValueError:
        check("double join rejected", True)
    try:
        batch.step(model, {"b": 1})
        check("missing token rejected", False)
    except ValueError:
        check("missing token rejected", True)
    batch.leave("b")
    batch.leave("d")
    check("empty batch drops its cache", batch.cache is None and len(batch) == 0)

    runner_section()
    kernel_section()
    patched_model_section()

    print(f"\n{count - len(fails)}/{count} passed")
    if fails:
        print("FAILED:", ", ".join(fails))
        sys.exit(1)


if __name__ == "__main__":
    main()
