#!/usr/bin/env python3
"""Unit test for LoopCD on Inkling 2 (patch 053, arXiv:2610.02185). Metal, no server.

Needs the `inkling2` env (mlx-lm with ml-explore/mlx-lm#2086); skips elsewhere.
Three tiny random looped Inkling 2 models share one set of weights: the stock
3-pass model, the same model with LoopCD installed, and a 1-pass model, whose
output is by construction the coda on the first pass's state.

  1. Guide: the paper's formula (z' = z_R + w (z_R - z_1), w = w_max (1 - (p1 -
     p2))); inside a thinking block the logits are the final pass's; with thinking
     excluded control tokens keep their probabilities and ordinary tokens their
     total mass.
  2. Thinking flags: a position is in a thinking block from the token that opens
     it to the next control token, carried across forwards.
  3. Install: at strength 0 the patched model returns the stock logits bit for
     bit over a chunked prefill and decode steps, on a cache list with the
     reference visits' entries appended.
  4. Reference: the reference logits equal the 1-pass model's logits on its own
     caches, prefill and decode.
  5. Guided logits equal the guide applied to the stock and 1-pass logits; the
     last-position readout equals the last row of the full one.
  6. Runner: a rejected verify suffix trimmed in place (rows that open and close a
     thinking block) leaves the caches and the thinking flag of a forward of the
     kept rows; DSpark's taps are the stock model's and every visit records its
     conv windows; the prefix cache entry survives its request and serves a
     prompt that extends it like a cold run.
  7. Lazy reference visits: inside a thinking block they do not run and the
     logits are the eager model's; the block's close runs them over the whole
     block and its guided logits equal the eager model's; rejected rows, a
     catch-up that then loses rows, and a prefix entry taken inside a block all
     leave the state of the kept rows.

  python scripts/eval/test_inkling2_loopcd_unit.py
"""
import importlib.util
import sys

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.inkling2") is None:
    print("SKIP: needs the inkling2 env")
    sys.exit(0)

from mlx.utils import tree_flatten  # noqa: E402
from mlx_lm.models import inkling2  # noqa: E402

from sglang.srt.hardware_backend.mlx import inkling2_loopcd as lc  # noqa: E402
from sglang.srt.hardware_backend.mlx.dspark_draft import TapCapture  # noqa: E402
from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner  # noqa: E402

fails, count = [], 0
FIRST_CONTROL, THINKING, CLOSE = 100, 110, 101


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def err(a, b):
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
}


def build(passes, weights=None):
    text = dict(TEXT, loop_config={"core_start": 3, "core_end": 6, "num_passes": passes, "gate_rank": 8,
                                   "is_varloop": False})
    model = inkling2.Model(inkling2.ModelArgs.from_dict({"model_type": "inkling2_loop", "text_config": text}))
    if weights is not None:
        model.update(weights)
    mx.eval(model.parameters())
    return model


def patched(weights, **kw):
    model = build(3, weights)
    ok = lc.patch_inkling2_loopcd(model, first_control=FIRST_CONTROL, thinking_token=THINKING, **kw)
    assert ok
    return model


def tok(ids):
    return mx.array([ids], dtype=mx.int32)


print("1. guide")
rng = np.random.default_rng(0)
z_r = rng.normal(0, 2, size=(1, 3, 120)).astype(np.float32)
z_1 = rng.normal(0, 2, size=(1, 3, 120)).astype(np.float32)
p = np.exp(z_r - z_r.max(-1, keepdims=True)); p /= p.sum(-1, keepdims=True)
top = np.sort(p, axis=-1)[..., -2:]
w = 0.5 * (1 - (top[..., 1:] - top[..., :1]))
want = z_r + w * (z_r - z_1)
got = np.array(lc.guide(mx.array(z_r), mx.array(z_1), None, strength=0.5, first_control=FIRST_CONTROL))
check("every position and token: z_R + w (z_R - z_1), w from the top-two margin", np.abs(got - want).max() < 1e-4,
      np.abs(got - want).max())
flags = mx.array([[False, True, False]])
got = np.array(lc.guide(mx.array(z_r), mx.array(z_1), flags, strength=0.5, first_control=FIRST_CONTROL))
check("a thinking position keeps the final pass's logits", np.abs(got[0, 1] - z_r[0, 1]).max() < 1e-5)
check("control tokens keep the final pass's logits", np.array_equal(got[..., FIRST_CONTROL:], z_r[..., FIRST_CONTROL:]))
lse = lambda x: np.log(np.exp(x).sum(-1))
check("ordinary tokens keep their total mass",
      np.abs(lse(got[..., :FIRST_CONTROL]) - lse(z_r[..., :FIRST_CONTROL])).max() < 1e-3)
shift = got[0, 0, :FIRST_CONTROL] - want[0, 0, :FIRST_CONTROL]
check("ordinary tokens are the guided logits up to a constant", np.ptp(shift) < 1e-3, np.ptp(shift))

print("2. thinking flags")
f = lambda ids, before: list(lc.scan_thinking(ids, before, first_control=FIRST_CONTROL, thinking_token=THINKING))
check("open, inside, closed by the next control token",
      f([5, THINKING, 7, 8, CLOSE, 9], False) == [False, True, True, True, False, False])
check("carried in from the previous forward", f([5, 6, CLOSE, 7], True) == [True, True, False, False])
check("a control token that is not the thinking token does not open one", f([CLOSE, 5], False) == [False, False])

print("3. install")
mx.random.seed(0)
stock = build(3)
weights = stock.parameters()
visits = len(stock.make_cache())
zero = patched(weights, strength=0.0)
cache_s, cache_z = stock.make_cache(), zero.make_cache()
check("the cache list gains one entry per coda layer and the thinking flags",
      len(cache_z) == visits + 3 and isinstance(cache_z[-1], lc.ThinkingEntry), (len(cache_z), visits))
prompt = [3, 17, 5, 9, 44, 2, 61, 7, 13, 21, 34, 55]
same = True
for chunk in (prompt[:5], prompt[5:], [99], [40], [41]):
    a, b = stock(tok(chunk), cache=cache_s), zero(tok(chunk), cache=cache_z)
    mx.eval(a, b)
    same &= bool(mx.array_equal(a, b).item())
check("strength 0: stock logits bit for bit over chunked prefill and decode", same)
check("the reference visits' caches advance with the request",
      all(int(cache_z[i][0].offset) == len(prompt) + 3 for i in (visits, visits + 1)),
      [int(cache_z[i][0].offset) for i in (visits, visits + 1)])

print("4. reference")
one = build(1, weights)
guided = patched(weights, guide_thinking=True)
cache_1, cache_g, cache_s = one.make_cache(), guided.make_cache(), stock.make_cache()
worst_ref = worst_guide = 0.0
for chunk in (prompt[:5], prompt[5:], [99], [40], [41]):
    z1 = one(tok(chunk), cache=cache_1)
    zr = stock(tok(chunk), cache=cache_s)
    out = guided(tok(chunk), cache=cache_g)
    ref = guided.loopcd_reference_logits()
    mx.eval(z1, zr, out, ref)
    worst_ref = max(worst_ref, err(ref, z1))
    worst_guide = max(worst_guide, err(out, lc.guide(zr, z1, None, strength=0.5, first_control=FIRST_CONTROL)))
check("reference logits equal the 1-pass model's, prefill and decode", worst_ref < 1e-4, worst_ref)

print("5. guided logits")
check("guided logits equal the guide over the stock and 1-pass logits", worst_guide < 1e-3, worst_guide)
full_cache, last_cache = guided.make_cache(), guided.make_cache()
full = guided(tok(prompt), cache=full_cache)
last = guided(tok(prompt), cache=last_cache, last_only=True)
check("last-position readout: one row, equal to the full readout's last",
      last.shape[1] == 1 and err(last[:, -1], full[:, -1]) < 1e-4, (last.shape, err(last[:, -1], full[:, -1])))
skip = patched(weights)
c = skip.make_cache()
out = skip(tok([5, THINKING, 7, CLOSE, 9]), cache=c)
zr = stock(tok([5, THINKING, 7, CLOSE, 9]), cache=stock.make_cache())
check("thinking excluded: positions inside the block are the stock logits",
      err(out[:, 1:3], zr[:, 1:3]) < 1e-5 and err(out[:, 4], zr[:, 4]) > 1e-4,
      (err(out[:, 1:3], zr[:, 1:3]), err(out[:, 4], zr[:, 4])))

print("6. runner")
model = patched(weights)
capture = TapCapture(model, [2, 5, visits])
runner = object.__new__(MlxModelRunner)
runner.model = model
runner.disable_radix_cache = True
runner._native_cache_only = True
runner._loopcd_thinking = True
runner._cache_layout = runner._native_cache_layout()
runner._dspark = None
runner._dspark_ctx = {}
check("the native layout counts the reference entries and the flags", runner._cache_layout.num_layers == visits + 3)
head = prompt[:10]
# Rows that open a thinking block, then close it: the kept two end inside it.
rows = [THINKING, 5, CLOSE, 7]
trimmed = runner._new_native_cache()
model(tok(head), cache=trimmed)
model(tok(rows), cache=trimmed)
runner._native_trim(cache=trimmed, windows=capture.windows, rows=4, rejected=2)
after_trim = model(tok([9]), cache=trimmed)
straight = runner._new_native_cache()
model(tok(head), cache=straight)
model(tok(rows[:2]), cache=straight)
after_straight = model(tok([9]), cache=straight)
check("a trimmed verify suffix leaves the state of a forward of the kept rows",
      err(after_trim, after_straight) < 1e-3, err(after_trim, after_straight))
check("the thinking flags are the kept rows'", trimmed[-1].slots[0] == ((True,),)
      and straight[-1].slots[0] == ((True,),), (trimmed[-1].slots[0], straight[-1].slots[0]))
unguided = stock(tok([9]), cache=(lambda c: (stock(tok(head + rows[:2]), cache=c), c)[1])(stock.make_cache()))
check("so the next token decodes unguided, as inside a thinking block", err(after_trim, unguided) < 1e-3,
      err(after_trim, unguided))
outside = runner._new_native_cache()
model(tok(head + [4, 5]), cache=outside)
plain = stock(tok([9]), cache=(lambda c: (stock(tok(head + [4, 5]), cache=c), c)[1])(stock.make_cache()))
check("while outside one the same step is guided", err(model(tok([9]), cache=outside), plain) > 1e-2,
      err(model(tok([9]), cache=outside), plain))
for t in ([CLOSE], [9]):
    a, b = model(tok(t), cache=trimmed), model(tok(t), cache=straight)
check("and the block's close is guided alike on both (visits run then, or already run)", err(a, b) < 1e-3, err(a, b))
stock_capture = TapCapture(stock, [2, 5, visits])
model(tok(prompt), cache=runner._new_native_cache())
stock(tok(prompt), cache=stock.make_cache())
check("DSpark taps are the stock model's", err(capture.taps(), stock_capture.taps()) == 0.0,
      err(capture.taps(), stock_capture.taps()))
check("and every visit, reference ones included, records its conv windows",
      sorted(capture.windows) == list(range(visits + 2)), sorted(capture.windows))

long_prompt = [(7 * i + 3) % 90 for i in range(30)]
cache = runner._new_native_cache()
model(tok(long_prompt[:20]), cache=cache)
runner._native_save_prefix("a", long_prompt[:20], cache)
model(tok(long_prompt[20:]), cache=cache)
for t in (5, 9, 17, 33):
    model(tok([t]), cache=cache)
tail = long_prompt[20:] + [44, 45, 46]
hit = model(tok(tail), cache=runner._native_restore_prefix())
cold = model(tok(long_prompt[:20] + tail), cache=runner._new_native_cache())[:, 20:]
check("the prefix cache entry serves a prompt that extends it like a cold run", err(hit, cold) < 1e-3, err(hit, cold))
again = model(tok(tail), cache=runner._native_restore_prefix())
check("and serves again", err(again, hit) < 1e-5, err(again, hit))

print("7. reference visits put off through a thinking block")
eager = patched(weights, lazy=False)
lazy_cache, eager_cache = model.make_cache(), eager.make_cache()
model(tok(head), cache=lazy_cache)
eager(tok(head), cache=eager_cache)
ref_offset = lambda c: int(c[visits][0].offset)
pending_rows = lambda c: sum(h.shape[1] for h, _ in c[-1].slots[1])
worst, offsets, pendings = 0.0, [], []
for t in ([THINKING], [5], [6], [7]):
    worst = max(worst, err(model(tok(t), cache=lazy_cache), eager(tok(t), cache=eager_cache)))
    offsets.append(ref_offset(lazy_cache))
    pendings.append(pending_rows(lazy_cache))
check("inside the block the logits are the eager model's", worst < 1e-4, worst)
check("the reference visits do not run there", offsets == [len(head)] * 4 and pendings == [1, 2, 3, 4], (offsets, pendings))
check("nor are they recorded for the trim", visits not in capture.windows and len(capture.windows) == visits,
      sorted(capture.windows))
worst = 0.0
for t in ([CLOSE], [9], [10]):
    worst = max(worst, err(model(tok(t), cache=lazy_cache), eager(tok(t), cache=eager_cache)))
check("the block's close runs them over the whole block: guided logits equal the eager model's", worst < 1e-3, worst)
check("and the reference caches are current again", ref_offset(lazy_cache) == ref_offset(eager_cache)
      and pending_rows(lazy_cache) == 0, (ref_offset(lazy_cache), ref_offset(eager_cache), pending_rows(lazy_cache)))

# A verify block inside the thinking block, two of its four rows rejected.
a = runner._new_native_cache()
model(tok(head), cache=a)
model(tok([THINKING, 5, 6, 7]), cache=a)
runner._native_trim(cache=a, windows=capture.windows, rows=4, rejected=2)
b = eager.make_cache()
eager(tok(head), cache=b)
eager(tok([THINKING, 5]), cache=b)
check("rejected rows leave the put-off state too", pending_rows(a) == 2 and a[-1].slots[0] == ((True, True),),
      (pending_rows(a), a[-1].slots[0]))
worst = 0.0
for t in ([CLOSE], [9]):
    worst = max(worst, err(model(tok(t), cache=a), eager(tok(t), cache=b)))
check("and the block closes like a forward of the kept rows", worst < 1e-3, worst)

# A verify block that closes the thinking block, catching up two put-off rows, then loses two rows.
a = runner._new_native_cache()
model(tok(head), cache=a)
for t in ([THINKING], [5]):
    model(tok(t), cache=a)
model(tok([6, CLOSE, 8, 9]), cache=a)
runner._native_trim(cache=a, windows=capture.windows, rows=4, rejected=2)
b = eager.make_cache()
eager(tok(head), cache=b)
for t in ([THINKING], [5], [6], [CLOSE]):
    eager(tok(t), cache=b)
worst = 0.0
for t in ([4], [9]):
    worst = max(worst, err(model(tok(t), cache=a), eager(tok(t), cache=b)))
check("a block that caught up and then lost rows leaves the kept rows' state", worst < 1e-3, worst)

# The prefix cache entry taken inside a thinking block carries the put-off rows.
a = runner._new_native_cache()
seq = head + [THINKING, 5, 6]
model(tok(head), cache=a)
for t in ([THINKING], [5], [6]):
    model(tok(t), cache=a)
runner._native_save_prefix("b", seq, a)
for t in ([7], [CLOSE], [9]):
    last_a = model(tok(t), cache=a)
restored = runner._native_restore_prefix()
for t in ([7], [CLOSE], [9]):
    last_r = model(tok(t), cache=restored)
check("a prefix entry taken inside a block serves its close", err(last_a, last_r) < 1e-4 and pending_rows(restored) == 0,
      err(last_a, last_r))

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
