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

    print(f"\n{count - len(fails)}/{count} passed")
    if fails:
        print("FAILED:", ", ".join(fails))
        sys.exit(1)


if __name__ == "__main__":
    main()
