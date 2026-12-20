#!/usr/bin/env python3
"""Unit test for the Inkling 2 DSpark draft and native-cache rollback (spec 13).

Tiny random models in place, no download, no server; needs the `inkling2` env
(mlx-lm with ml-explore/mlx-lm#2086).

  1. Taps: the capture names visits across a looped core, its final tap is the
     language model's output, and capturing leaves the logits unchanged.
  2. Context: committing taps in pieces equals one commit, including the
     newest-window cut and positions committed twice; a gap is refused.
  3. Draft: a block yields block_size - 1 proposals inside the real vocabulary.
  4. Rollback: after a drafting forward on native caches (rotating windows that
     have wrapped, full-attention KV, conv states), restoring the mark and
     replaying the kept rows gives the logits and caches of a run that never saw
     the rejected rows.
  5. Trim: cutting the rejected rows in place (KV offset, rotating tail, conv
     windows recorded by the capture) gives the same, with no replay.

  python scripts/eval/test_dspark_draft_unit.py
"""
import sys
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import importlib.util  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.inkling2") is None:
    print("SKIP: this env's mlx-lm has no inkling2 (run in sglang-101-inkling)")
    raise SystemExit(0)

from mlx_lm.models import inkling2  # noqa: E402

from sglang.srt.hardware_backend.mlx import dspark_draft as dd  # noqa: E402
from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner  # noqa: E402

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def maxdiff(a, b):
    return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32))))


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
VISITS = 3 + 3 * 3 + 2
MTP = {"block_size": 4, "head_dim": 16, "hidden_size": 64, "intermediate_size": 96, "markov_head_type": "rnn_hidden",
       "markov_rank": 8, "num_attention_heads": 4, "num_hidden_layers": 3, "num_key_value_heads": 2,
       "rms_norm_eps": 1e-6, "rope_theta": 1e6, "sliding_window_size": 6, "target_layer_ids": [2, 7, 11, VISITS]}

mx.random.seed(0)
target = inkling2.Model(inkling2.ModelArgs.from_dict({"model_type": "inkling2_loop", "text_config": TEXT}))
mx.eval(target.parameters())
cfg = dd.DSparkConfig({"text_config": TEXT, "mtp_config": MTP})
draft = dd.DSparkModel(cfg)
mx.eval(draft.parameters())
# Random weights everywhere, including the zero-initialised mixes.
draft.update({"mask_embed": mx.random.normal((64,)) * 0.1, "fuse_weight": mx.random.normal((4, 4))})
draft.bind(target)

tokens = mx.array([[5, 17, 3, 99, 42, 7, 64, 11, 23, 8, 90, 31, 2, 77, 14, 50]], dtype=mx.int32)

print("1. taps")
plain = target(tokens)
capture = dd.TapCapture(target, cfg.target_layer_ids)
captured = target(tokens)
check("capturing leaves the logits unchanged", maxdiff(plain, captured) == 0.0)
check("every tap visit is recorded", sorted(capture.captured) == sorted(cfg.target_layer_ids), sorted(capture.captured))
check("the visit count covers the looped core", capture.visit == VISITS, capture.visit)
taps = capture.taps()
check("taps are [1, rows, 4 * hidden]", tuple(taps.shape) == (1, tokens.shape[1], 4 * 64), taps.shape)
final = target.model.language_model(tokens)
check("the final tap is the language model's output", maxdiff(capture.captured[VISITS], final) == 0.0)

print("2. context")
whole = dd.DSparkContext(draft)
whole.commit(taps, 0)
pieces = dd.DSparkContext(draft)
pieces.commit(taps[:, :5], 0)
pieces.commit(taps[:, 3:11], 3)
pieces.commit(taps[:, 11:], 11)
check("pieces equal one commit (fed)", pieces.fed == whole.fed == tokens.shape[1])
check("pieces equal one commit (kept window)",
      all(maxdiff(a[0], b[0]) < 1e-5 and maxdiff(a[1], b[1]) < 1e-5 for a, b in zip(pieces.layers, whole.layers))
      and whole.layers[0][0].shape[2] == cfg.context_positions)
try:
    pieces.commit(taps[:, :2], tokens.shape[1] + 3)
    refused = False
except ValueError:
    refused = True
check("a gap in the context is refused", refused)

print("3. draft")
props = whole.propose(anchor=33, count=cfg.block_size - 1)
check("a block yields block_size - 1 proposals", len(props) == cfg.block_size - 1, props)
check("proposals fall in the real vocabulary", all(0 <= t < TEXT["unpadded_vocab_size"] for t in props), props)

print("4. rollback")
runner = object.__new__(MlxModelRunner)
prompt, kept, rejected = tokens[:, :12], tokens[:, 12:14], tokens[:, 14:16]
cache = target.make_cache()
target(prompt, cache=cache)
mark = runner._native_mark(cache)
target(mx.concatenate([kept, rejected], axis=1), cache=cache)  # anchor + drafts, two wrong
runner._native_restore(cache, mark)
replayed = target(kept, cache=cache)
next_after_rollback = target(mx.array([[9]], dtype=mx.int32), cache=cache)
ref_cache = target.make_cache()
target(prompt, cache=ref_cache)
ref_replayed = target(kept, cache=ref_cache)
ref_next = target(mx.array([[9]], dtype=mx.int32), cache=ref_cache)
check("the window had wrapped before the drafting forward", int(cache[0][0].offset) > TEXT["sliding_window_size"])
check("replayed rows equal a run without the rejected rows", maxdiff(replayed, ref_replayed) < 1e-4, maxdiff(replayed, ref_replayed))
check("the next step equals it too", maxdiff(next_after_rollback, ref_next) < 1e-4, maxdiff(next_after_rollback, ref_next))
check("offsets equal", all(int(a[0].offset) == int(b[0].offset) for a, b in zip(cache, ref_cache)))

print("5. trim in place")
check("the capture records conv windows", capture.records_windows)
for rejected in (1, 3):
    cache = target.make_cache()
    target(prompt, cache=cache)
    rows = mx.concatenate([kept, mx.array([[61, 62, 63][:rejected]], dtype=mx.int32)], axis=1)
    target(rows, cache=cache)
    windows = capture.windows
    check(f"windows for every visit ({rejected} rejected)", len(windows) == VISITS and all(len(w) == 4 for w in windows.values()))
    runner._native_trim(cache=cache, windows=windows, rows=rows.shape[1], rejected=rejected)
    after = target(mx.array([[9]], dtype=mx.int32), cache=cache)
    ref_cache = target.make_cache()
    target(prompt, cache=ref_cache)
    target(kept, cache=ref_cache)
    ref_after = target(mx.array([[9]], dtype=mx.int32), cache=ref_cache)
    check(f"trimming {rejected} rows equals a run without them", maxdiff(after, ref_after) < 1e-4, maxdiff(after, ref_after))
    check(f"offsets equal after trimming {rejected}", all(int(a[0].offset) == int(b[0].offset) for a, b in zip(cache, ref_cache)))

print("6. shared steps keep the context fed")
from sglang.srt.hardware_backend.mlx.inkling2_batch import NativeBatch, NativeCacheMap  # noqa: E402

prompts = {"p": [5, 17, 3, 99, 42, 7, 64, 11, 23], "q": [8, 90, 31, 2, 77, 14, 50, 12, 6, 19, 44, 3, 70]}
solo_ctx, shared_ctx, caches, nxt = {}, {}, {}, {}
for rid, p in prompts.items():
    c = target.make_cache()
    out = target(mx.array([p], dtype=mx.int32), cache=c)
    ctx = dd.DSparkContext(draft)
    ctx.commit(capture.taps(), 0)
    solo_ctx[rid], shared_ctx[rid], caches[rid] = ctx, ctx.snapshot(), c
    nxt[rid] = int(mx.argmax(out[0, -1]))
# Solo reference: each request's next three tokens, committing its own taps.
import copy as _copy  # noqa: E402
solo_tokens = {}
for rid in prompts:
    c = _copy.deepcopy(caches[rid])
    tok, pos, toks = nxt[rid], len(prompts[rid]), []
    for _ in range(3):
        out = target(mx.array([[tok]], dtype=mx.int32), cache=c)
        solo_ctx[rid].commit(capture.taps(), pos)
        pos += 1
        tok = int(mx.argmax(out[0, -1]))
        toks.append(tok)
    solo_tokens[rid] = toks
r = object.__new__(MlxModelRunner)
r.model = target
r._native_cache_only = True
r._dspark = draft
r._dspark_capture = capture
r._dspark_ctx = dict(shared_ctx)
r._native_batch = NativeBatch()
r._req_caches = NativeCacheMap(r._native_batch, {rid: caches[rid] for rid in prompts})
toks = {rid: [] for rid in prompts}
for step in range(3):
    order = ["q", "p"] if step % 2 else ["p", "q"]
    inputs = mx.array([[nxt[rid]] for rid in order], dtype=mx.int32)
    logits, _ = r._native_batch_decode(order, inputs)
    picks = [int(t) for t in mx.argmax(logits, axis=-1).tolist()]
    for rid, t in zip(order, picks):
        nxt[rid] = t
        toks[rid].append(t)
check("shared-step tokens equal solo", toks == solo_tokens, (toks, solo_tokens))
check("each context is fed through the shared steps",
      all(r._dspark_ctx[rid].fed == len(prompts[rid]) + 3 for rid in prompts),
      {rid: r._dspark_ctx[rid].fed for rid in prompts})
for rid in prompts:
    d = max(maxdiff(a[0], b[0]) for a, b in zip(r._dspark_ctx[rid].layers, solo_ctx[rid].layers))
    check(f"{rid}: the fed context equals one fed by solo steps", d < 1e-4, d)
    check(f"{rid}: it proposes what the solo context proposes",
          r._dspark_ctx[rid].propose(nxt[rid], 3) == solo_ctx[rid].propose(nxt[rid], 3))
r._dspark_commit("p", r._dspark_ctx["p"].fed + 2, capture.taps()[:1])
check("a gap drops the context instead of raising", "p" not in r._dspark_ctx)

r._lookup_state, r._lookup_off = {}, set()
r._lookup_decode_start(req_ids=["p", "q"], plain_logits=True)
check("a shared step pauses lookup decode (the next lone step may reopen it)", not r._lookup_off)
r._lookup_decode_start(req_ids=["p", "q"], plain_logits=False)
check("logit edits, logprobs or hooks still end it", r._lookup_off == {"p", "q"})

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
