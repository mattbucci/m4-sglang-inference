#!/usr/bin/env python3
"""Where a Qwen4 drafting forward's time goes (issue #70). Raw MLX, no server.

The target runs with the preset's decode kernels (030, 086, 088 to 091) and the MTP
head (patch 081) drafts through the server's own context (``Qwen4MtpContext``).
At each depth, after a prefill, it times:

  plain     one-row steps, pipelined and synchronous (a lookup step is synchronous);
  parts     the head's layer on one row, its pick (mixer, LM head, argmax) and the
            LM head alone, each repeated in one graph so host time drops out, and
            the pick over the first 32K rows of the LM head;
  cycles    drafting cycles of k = 1..3 drafts as the server runs them: the head
            proposes (one host wait a draft), then the target verifies k + 1 rows
            and its picks are read back. Every draft is kept, so each cycle costs
            the same whatever the head proposes. ``--lazy`` adds cycles whose
            proposals stay on the GPU, which starts them while the host builds the
            verify forward; nothing is read back until the verify's picks.

    python scripts/bench/qwen4_draft_cost_probe.py --out <json>   (sglang-101-qwen4 env;
    MLX_MAX_MB_PER_BUFFER=200 as the preset; no server may be running)
"""
import argparse
import json
import os
import statistics
import sys
import time

import mlx.core as mx

from sglang.srt.hardware_backend.mlx.gqa_shared_attention import verify_rows

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mlx_decode_census as census  # noqa: E402

FUSIONS = "moe_router,decode_linears,qwen4_hc,qwen4_gdn,qwen4_moe,qwen4_qsa"


def med(xs):
    return round(statistics.median(xs), 3)


class Tap:
    """The target's four-stream hidden state before its final mixer, per forward."""

    def __init__(self, model):
        self.last = None
        mixer = model.model.hyper_connection_mixer
        base, tap = type(mixer), self

        class _Tap(base):
            def __call__(self, hyper):
                tap.last = hyper
                return super().__call__(hyper)

        mixer.__class__ = _Tap


def cache_offset(cache):
    """Tokens in the target's attention caches."""
    for c in cache:
        for entry in getattr(c, "caches", (c,)):
            if isinstance(getattr(entry, "offset", None), int) and getattr(entry, "keys", None) is not None:
                return entry.offset
    raise RuntimeError("no attention cache")


def time_repeat(fn, n, reps=5):
    """GPU-paced ms of one call of fn, from n calls in one graph (median of reps)."""
    out = []
    for _ in range(reps):
        mx.eval(fn(1))
        t0 = time.perf_counter()
        mx.eval(fn(n))
        out.append((time.perf_counter() - t0) * 1e3 / n)
    return med(out)


def lazy_propose(ctx, stream, count):
    """propose_stream without host waits: the drafts as one int32 array."""
    if ctx.guessed:
        for entry in ctx.cache:
            entry.trim(ctx.guessed)
        ctx.position -= ctx.guessed
        ctx.guessed = 0
    hidden = ctx.held[0] if len(ctx.held) == 1 else mx.concatenate(ctx.held, axis=1)
    n = min(len(stream) - 1 - ctx.position, hidden.shape[1])
    ctx.held = [hidden[:, n:]] if n < hidden.shape[1] else []
    last = ctx._feed(stream[ctx.position + 1 : ctx.position + 1 + n], hidden[:, :n])[:, -1:]
    draft = ctx.draft
    picks = [mx.argmax(draft._lm_head_fn(last), axis=-1).astype(mx.int32)]
    while len(picks) < count:
        embed = draft._input_embed(picks[-1]) * draft._input_embed_scale
        last = draft._forward_hidden(embed, last, ctx.cache)
        ctx.position += 1
        ctx.guessed += 1
        picks.append(mx.argmax(draft._lm_head_fn(last), axis=-1).astype(mx.int32))
    return mx.concatenate(picks, axis=1)


def reject_cycles(eng, tap, ctx, stream, k, n, capture, parts=("gdn", "attention")):
    """n lazy drafting cycles of k drafts in which every draft is thrown away, as the server
    rolls a wrong draft back (Qwen4StateCapture: recurrent states cut to the kept row, attention
    caches shortened to it). ``parts`` leaves a piece of the rollback out, to find its cost: the
    caches are then wrong, which changes no timing."""
    tot = []
    for _ in range(n):
        t0 = time.perf_counter()
        start = cache_offset(eng.cache)
        drafts = lazy_propose(ctx, stream, k)
        mx.async_eval(drafts)
        rows = mx.concatenate([mx.array([[stream[-1]]], dtype=mx.int32), drafts], axis=1)
        mark = capture.mark(eng.cache)
        capture.arm()
        with verify_rows():
            picks = mx.argmax(eng.logits(rows)[0], axis=-1)
        records = capture.take()
        taps = tap.last
        mx.async_eval(picks, taps)
        got = picks.tolist()
        if "gdn" in parts:
            if not capture.accept(cache=eng.cache, records=records, kept=1, rows=k + 1):
                raise SystemExit("the capture did not record every recurrent layer")
        if "attention" in parts:
            capture.set_offset(eng.cache, start + 1)
        del mark
        stream.append(got[0])
        ctx.commit(taps[:, :1], len(stream) - 2)
        tot.append((time.perf_counter() - t0) * 1e3)
    return {"cycle_ms": med(tot)}


def cycles(eng, tap, ctx, stream, k, n, lazy):
    """n drafting cycles of k drafts; per-cycle propose / verify / total ms."""
    prop, ver, tot = [], [], []
    for _ in range(n):
        t0 = time.perf_counter()
        if lazy:
            drafts = lazy_propose(ctx, stream, k)
            # The GPU runs the head while the host builds the verify forward.
            mx.async_eval(drafts)
            rows = mx.concatenate([mx.array([[stream[-1]]], dtype=mx.int32), drafts], axis=1)
        else:
            drafts = ctx.propose_stream(stream, k)
            rows = mx.array([[stream[-1]] + drafts], dtype=mx.int32)
        t1 = time.perf_counter()
        start = len(stream) - 1
        with verify_rows():
            picks = mx.argmax(eng.logits(rows)[0], axis=-1)
        taps = tap.last
        mx.async_eval(picks, taps)
        got = picks.tolist()
        t2 = time.perf_counter()
        kept = rows[0, 1:].tolist() if lazy else drafts
        stream.extend(kept + [got[-1]])
        ctx.commit(taps, start)
        prop.append((t1 - t0) * 1e3)
        ver.append((t2 - t1) * 1e3)
        tot.append((t2 - t0) * 1e3)
    return {"propose_ms": med(prop), "verify_ms": med(ver), "cycle_ms": med(tot)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen4-35B-A3B-4bit")
    ap.add_argument("--draft", default=os.path.expanduser("~/AI/models/mtp-drafts/Qwen4-35B-A3B-mtp"))
    ap.add_argument("--depths", default="1024,8192")
    ap.add_argument("--fuse", default=FUSIONS)
    ap.add_argument("--cycles", type=int, default=24)
    ap.add_argument("--lazy", action="store_true")
    ap.add_argument("--head-history", action="store_true",
                    help="the head holds the whole prompt, as in serving (QwenMtpContext.keeps_prompt): its cache "
                         "is fed a row a prompt token (random hidden states) before the cycles")
    ap.add_argument("--reject", action="store_true",
                    help="add lazy cycles whose drafts are all rolled back (the server's rollback), whole and "
                         "with the recurrent cut or the attention trim left out")
    ap.add_argument("--submit-parts", type=int, default=5,
                    help="SGLANG_MLX_DECODE_SUBMIT_PARTS as the preset sets it (patches 038, 075); 1 is off")
    ap.add_argument("--hc-rows", type=int, default=0, help="qwen4_hc_kernels.MAX_ROWS (0 keeps it)")
    ap.add_argument("--verify-kernels", default="",
                    help="verify rows through these kernels: gdn, hc (SGLANG_MLX_QWEN4_VERIFY_KERNELS) "
                         "and qsa (SGLANG_MLX_QWEN4_QSA_VERIFY_ROWS, change 100)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.verify_kernels:
        from sglang.srt.hardware_backend.mlx import qwen4_gdn_kernels, qwen4_hc_kernels

        qwen4_gdn_kernels.VERIFY_ROWS = "gdn" in a.verify_kernels.split(",")
        qwen4_hc_kernels.VERIFY_ROWS = "hc" in a.verify_kernels.split(",")
        if "qsa" in a.verify_kernels.split(","):
            from sglang.srt.hardware_backend.mlx import qwen4_qsa_kernels

            qwen4_qsa_kernels.VERIFY_ROWS = True
    if a.hc_rows:
        from sglang.srt.hardware_backend.mlx import qwen4_hc_kernels

        qwen4_hc_kernels.MAX_ROWS = a.hc_rows

    from sglang.srt.hardware_backend.mlx.qwen4_mtp_draft import _context_cls, load_qwen4_mtp

    mx.set_cache_limit(4 << 30)
    model_dir = census.resolve_model_dir(a.model)
    eng = census.Engine(model_dir)
    fused = census.install_fusions(eng.model, [f for f in a.fuse.split(",") if f])
    tap = Tap(eng.lm)
    if a.submit_parts > 1:
        from sglang.srt.hardware_backend.mlx.decode_submit import patch_decode_submit_layers

        print(f"submit parts {a.submit_parts}: {patch_decode_submit_layers(layers=eng.layers, parts=a.submit_parts)} "
              "layers submit early", flush=True)
    draft = load_qwen4_mtp(a.draft, eng.lm, quantize_bits=8)
    ctx_cls = _context_cls()
    depths = [int(d) for d in a.depths.split(",")]
    ids = census.prompt_ids(model_dir, max(depths) + 2048)
    res = {"model": a.model, "fusions": a.fuse, "submit_parts": a.submit_parts, "mlx": mx.__version__, "depths": []}

    lm_head = eng.lm.lm_head
    for depth in depths:
        row = {"depth": depth}
        pre_s, _ = eng.prefill(ids[: depth - 16], 1024)
        # The prompt's last 16 positions give the head its first taps, as the server's tail entry.
        tail = mx.array([ids[depth - 16 : depth]], dtype=mx.int32)
        eng.logits(tail)
        ctx = ctx_cls(draft)
        ctx.commit(tap.last, depth - 16)
        stream = list(ids[:depth])
        mx.eval(tap.last)
        print(f"== depth {depth}: prefill {pre_s:.1f}s", flush=True)

        y = mx.array([stream[-1]], dtype=mx.int32)
        y, _ = census.loop_pipelined(eng.step_full, y, 8)
        y, piped = census.loop_pipelined(eng.step_full, y, 48)
        y, sync, build = census.loop_sync(eng.step_full, y, 48)
        row["plain"] = {"pipelined_ms": med(piped), "sync_ms": med(sync), "build_ms": med(build)}
        print(f"plain: pipelined {med(piped):.2f} ms, synchronous {med(sync):.2f} (build {med(build):.2f})", flush=True)
        # The plain steps wrote rows of their own tokens: the stream follows the cache from here.
        offset = cache_offset(eng.cache)
        last = mx.argmax(eng.logits(mx.array([[ids[offset]]], dtype=mx.int32))[0, -1]).item()
        stream = list(ids[: offset + 1]) + [last]
        ctx = ctx_cls(draft)
        if a.head_history:
            width = tap.last.shape[-1]
            for lo in range(0, offset, 1024):
                n = min(1024, offset - lo)
                ctx.commit((mx.random.normal((1, n, width)) * 0.5).astype(tap.last.dtype), lo)
                ctx._feed_held(ids[lo + 1 : lo + 1 + n])
        ctx.commit(tap.last, offset)
        mx.eval(tap.last)

        # Parts, each repeated in one graph.
        hid = tap.last[:, -1:]
        last_hidden = mx.zeros_like(hid)

        def head_layer(n, hcache=draft.make_cache()):
            outs = []
            for _ in range(n):
                e = draft._input_embed(mx.array([[1]], dtype=mx.int32))
                outs.append(draft._forward_hidden(e, hid, hcache))
            for c in hcache[0].caches:
                if c.keys is not None and c.offset > 64:
                    c.offset = 64
            return outs

        def pick(n):
            return [mx.argmax(draft._lm_head_fn(hid + 0.001 * i), axis=-1) for i in range(n)]

        mixed = draft.head.hyper_connection_mixer(hid)
        mx.eval(mixed)

        def head_only(n):
            return [mx.argmax(lm_head(mixed + 0.001 * i), axis=-1) for i in range(n)]

        def head_32k(n):
            w, s, b = lm_head.weight[:32768], lm_head.scales[:32768], lm_head.biases[:32768]
            return [mx.argmax(mx.quantized_matmul(mixed + 0.001 * i, w, s, b, transpose=True,
                                                  group_size=lm_head.group_size, bits=lm_head.bits), axis=-1)
                    for i in range(n)]

        parts = {
            "head_layer_ms": time_repeat(head_layer, 16),
            "pick_ms": time_repeat(pick, 16),
            "lm_head_argmax_ms": time_repeat(head_only, 16),
            "lm_head_32k_argmax_ms": time_repeat(head_32k, 16),
        }
        row["parts"] = parts
        print("parts: " + ", ".join(f"{k} {v:.2f}" for k, v in parts.items()), flush=True)

        row["cycles"] = {}
        for k in (1, 2, 3):
            for suffix, lazy in [("", False)] + ([("-lazy", True)] if a.lazy else []):
                cycles(eng, tap, ctx, stream, k, 4, lazy)
                r = cycles(eng, tap, ctx, stream, k, a.cycles, lazy)
                name = f"k{k}{suffix}"
                row["cycles"][name] = r
                print(f"{name}: propose {r['propose_ms']:.2f} ms, verify {r['verify_ms']:.2f}, "
                      f"cycle {r['cycle_ms']:.2f}", flush=True)
        if a.reject:
            from sglang.srt.hardware_backend.mlx.qwen4_draft_rollback import Qwen4StateCapture

            capture = Qwen4StateCapture(eng.lm)
            for k in (1, 2):
                for name, parts in (("reject", ("gdn", "attention")), ("reject-no-gdn-cut", ("attention",)),
                                    ("reject-no-trim", ("gdn",))):
                    reject_cycles(eng, tap, ctx, stream, k, 4, capture, parts)
                    r = reject_cycles(eng, tap, ctx, stream, k, a.cycles, capture, parts)
                    row["cycles"][f"k{k}-{name}"] = r
                    print(f"k{k}-{name}: cycle {r['cycle_ms']:.2f}", flush=True)
                # Put the caches back in step with the stream before the next count.
                stream[:] = stream[: cache_offset(eng.cache) + 1]
        res["depths"].append(row)
        mx.clear_cache()
    res["fused"] = {k: str(v) for k, v in fused.items()}
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
