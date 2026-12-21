#!/usr/bin/env python3
"""What the MTP head's pick costs, and what picking from a shortlist would cost instead. Raw MLX.

A draft is the argmax of the target's LM head (248K rows) on the head's output row. A draft only has to
be right often, so it could be picked among a shortlist of tokens (the prompt's own and the frequent
ones): the LM head's packed rows, scales and biases gathered once a request. This times the full pick
against shortlists of several sizes, next to one step of the head's layer and the gather itself, and
checks that the shortlist's logits are the full logits of those rows.

  python scripts/bench/qwen4_draft_pick_probe.py --out <json>
  (sglang-101-qwen4 env; no server may be running)
"""
import argparse
import json
import os
import statistics
import sys
import time

import mlx.core as mx

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_decode_census as census  # noqa: E402


def timed(fn, steps):
    for _ in range(16):
        fn()
    ms = []
    for _ in range(steps):
        t = time.perf_counter()
        fn()
        ms.append((time.perf_counter() - t) * 1e3)
    return round(statistics.median(ms), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--draft", default=os.path.expanduser("~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp"))
    ap.add_argument("--sizes", default="2048,4096,8192,16384,32768,65536")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--head-rows", type=int, default=4096, help="rows in the head's cache for the layer step")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from sglang.srt.hardware_backend.mlx.qwen4_mtp_draft import _context_cls, load_qwen4_mtp

    mx.set_cache_limit(4 << 30)
    eng = census.Engine(census.resolve_model_dir(a.model))
    draft = load_qwen4_mtp(a.draft, eng.lm, quantize_bits=8)
    lin = draft._embed if draft._tied else draft._lm_head
    weight, scales, biases = lin["weight"], lin["scales"], lin.get("biases")
    vocab = weight.shape[0]
    width = draft.head.hc * draft.head.d
    mx.random.seed(0)
    hidden = (mx.random.normal((1, 1, width)) * 0.5).astype(mx.bfloat16)
    mixed = draft.head.hyper_connection_mixer(hidden)
    mx.eval(hidden, mixed)
    res = {"vocab": vocab, "bits": lin.bits, "group_size": lin.group_size, "mode": lin.mode, "tied": bool(draft._tied)}

    full = draft._lm_head_fn(hidden)
    mx.eval(full)
    res["full_pick_ms"] = timed(lambda: mx.eval(mx.argmax(draft._lm_head_fn(hidden), axis=-1)), a.steps)
    res["full_logits_ms"] = timed(lambda: mx.eval(draft._lm_head_fn(hidden)), a.steps)
    res["mixer_ms"] = timed(lambda: mx.eval(draft.head.hyper_connection_mixer(hidden)), a.steps)
    print(f"full pick over {vocab} rows: {res['full_pick_ms']:.3f} ms (logits alone {res['full_logits_ms']:.3f}, "
          f"the mixer before them {res['mixer_ms']:.3f})", flush=True)

    res["shortlists"] = []
    for size in [int(s) for s in a.sizes.split(",")]:
        rows = mx.sort(mx.random.permutation(vocab)[:size])
        t0 = time.perf_counter()
        w, s, b = weight[rows], scales[rows], None if biases is None else biases[rows]
        mx.eval(w, s, b)
        gather_ms = (time.perf_counter() - t0) * 1e3

        def logits():
            m = draft.head.hyper_connection_mixer(hidden)
            return mx.quantized_matmul(m, w, scales=s, biases=b, transpose=True,
                                       group_size=lin.group_size, bits=lin.bits, mode=lin.mode)

        def pick():
            mx.eval(rows[mx.argmax(logits(), axis=-1)])

        short = logits()
        same = bool(mx.array_equal(short, full[..., rows]).item())
        worst = float(mx.max(mx.abs(short.astype(mx.float32) - full[..., rows].astype(mx.float32))).item())
        row = {"rows": size, "pick_ms": timed(pick, a.steps), "gather_ms": round(gather_ms, 2),
               "logits_equal": same, "max_abs_diff": worst}
        res["shortlists"].append(row)
        print(f"shortlist of {size:>6} rows: {row['pick_ms']:.3f} ms a pick; gathered in {gather_ms:.1f} ms; "
              f"logits equal the full ones: {same} (max diff {worst:.4f})", flush=True)

    # One step of the head's layer at a bounded history, for scale.
    ctx = _context_cls()(draft)
    fed = 0
    while fed < a.head_rows:
        n = min(1024, a.head_rows - fed)
        ctx.commit((mx.random.normal((1, n, width)) * 0.5).astype(mx.bfloat16), fed)
        ctx._feed_held(mx.random.randint(0, 1000, (n,)).tolist())
        fed += n
    last = ctx.last_hidden
    embed = draft._input_embed(mx.array([[1]], dtype=mx.int32)) * draft._input_embed_scale
    mx.eval(embed, last)

    def step():
        out = draft._forward_hidden(embed, last, ctx.cache)
        mx.eval(out)
        for entry in ctx.cache:
            entry.trim(1)

    res["head_layer_ms"] = timed(step, a.steps)
    print(f"one head layer step at {a.head_rows} rows of history: {res['head_layer_ms']:.3f} ms", flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
