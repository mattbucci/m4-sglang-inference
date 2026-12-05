#!/usr/bin/env python3
"""Unit test for patch 081 (Qwen4's MTP head as a draft, and its rollback). A tiny
random Qwen4 built from mlx-lm's own classes; no download, no server.

  1. Rollback: a drafting forward of R rows with the capture armed, cut back to K kept
     rows (accept + set_offset), leaves every cache as a forward of the K rows alone
     would: the attention keys and block keys, the GatedDeltaNet conv and recurrent
     states, the n-gram layer's short-conv window and token history. The next
     forward's logits then match as well.
  2. mark / restore puts every cache back to where the drafting forward started.
  3. The head: release names load (fold, expert split, block inject), the input
     fusion matches the upstream formula, a chain of drafts runs on its own cache, and
     MixerCapture taps the four streams before the final mixer.

  python scripts/eval/test_qwen4_mtp_unit.py   (sglang-100-qwen4 env)
"""
import copy
import sys

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen4_draft_rollback as rb  # noqa: E402
from sglang.srt.hardware_backend.mlx import qwen4_mtp_draft as mtp  # noqa: E402

fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    detail = "" if cond else str(detail)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + detail) if detail else ''}")


TEXT = {
    "model_type": "qwen4_moe_text", "hidden_size": 64, "num_hidden_layers": 4,
    "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
    "ple_layer_ids": [2], "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 32,
    "partial_rotary_factor": 0.25,
    "rope_parameters": {"mrope_interleaved": True, "mrope_section": [2, 1, 1], "partial_rotary_factor": 0.25,
                        "rope_theta": 10000, "rope_type": "default"},
    "linear_conv_kernel_dim": 4, "linear_key_head_dim": 16, "linear_num_key_heads": 2,
    "linear_num_value_heads": 4, "linear_value_head_dim": 16, "num_experts": 4, "num_experts_per_tok": 2,
    "moe_intermediate_size": 32, "shared_expert_intermediate_size": 32, "hc_count": 4, "hc_lowrank": 16,
    "indexer_budget": 8, "indexer_compress_ratio": 4, "indexer_head_dim": 16, "indexer_kv_heads": 1,
    "indexer_n_heads": 2, "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 1000,
    "make_ngram_vocab_size_divisible_by": 8, "ple_conv_kernel_size": 4, "ple_embed_dim": 32,
    "vocab_size": 512, "eos_token_id": 511, "bos_token_id": 511, "rms_norm_eps": 1e-6,
    "full_attention_interval": 4, "output_gate_type": "sigmoid", "tie_word_embeddings": False,
    "max_position_embeddings": 4096, "split_ngram_parts": 1, "mtp_num_hidden_layers": 1,
}
CFG = {"model_type": "qwen4_moe", "text_config": TEXT, "image_token_id": 500, "video_token_id": 501,
       "vision_start_token_id": 502, "vision_end_token_id": 503, "tie_word_embeddings": False}

from mlx_lm.models.qwen4_exp.config import ModelArgs  # noqa: E402
from mlx_lm.models.qwen4_exp.model import Model  # noqa: E402

mx.random.seed(0)
model = Model(ModelArgs.from_dict(CFG))
params = [(k, mx.random.normal(v.shape) * 0.05) for k, v in __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(model.parameters())]
model.load_weights(params)
mx.eval(model.parameters())
capture = rb.Qwen4StateCapture(model)
taps = rb.MixerCapture(model)


def state_arrays(cache):
    out = []
    for i, entry in enumerate(cache):
        if i in capture.attention:
            for sub in entry.caches[:2]:
                out += [sub.keys[..., : sub.offset, :], sub.values[..., : sub.offset, :]]
        else:
            out += [c for c in entry.cache if c is not None]
    return out


def same(a, b, tol=2e-3):
    if len(a) != len(b):
        return False, f"{len(a)} vs {len(b)} arrays"
    worst = 0.0
    for x, y in zip(a, b):
        if x.shape != y.shape:
            return False, f"shape {x.shape} vs {y.shape}"
        worst = max(worst, float(mx.abs(x.astype(mx.float32) - y.astype(mx.float32)).max()))
    return worst <= tol, worst


print("1. rollback")
prompt = mx.array([[(13 * i + 7) % 480 + 1 for i in range(37)]])
for rows, kept in [(3, 1), (3, 2), (4, 1), (2, 1), (6, 3)]:
    base = model.make_cache()
    mx.eval(model(prompt, cache=base))
    ref = copy.deepcopy(base)
    draft_rows = mx.array([[101 + j for j in range(rows)]])
    capture.arm()
    mx.eval(model(draft_rows, cache=base))
    rec = capture.take()
    ok = capture.accept(cache=base, records=rec, kept=kept, rows=rows)
    capture.set_offset(base, 37 + kept)
    mx.eval(model(draft_rows[:, :kept], cache=ref))
    s, worst = same(state_arrays(base), state_arrays(ref))
    nxt = mx.array([[77, 78]])
    a = model(nxt, cache=base)
    b = model(nxt, cache=ref)
    s2, w2 = same([a], [b], tol=5e-3)
    check(f"{rows} rows cut to {kept}: caches as a {kept}-row forward, next logits match", ok and s and s2, (worst, w2))

print("2. mark / restore")
base = model.make_cache()
mx.eval(model(prompt, cache=base))
before = [mx.array(x) for x in state_arrays(base)]
mark = capture.mark(base)
mx.eval(model(mx.array([[5, 6, 7]]), cache=base))
capture.restore(base, mark)
s, worst = same(state_arrays(base), before, tol=0)
check("restore returns every cache to the mark", s, worst)

print("3. head")
args = model.args.text
head = mtp.Qwen4MtpHead(args)
flat = __import__("mlx.utils", fromlist=["tree_flatten"]).tree_flatten(head.parameters())
release = {}
for k, v in flat:
    name = "mtp." + k
    if "switch_mlp.gate_proj" in k:
        up = dict(flat)[k.replace("gate_proj", "up_proj")]
        release[name.replace("switch_mlp.gate_proj.weight", "experts.gate_up_proj")] = mx.concatenate([v, up], axis=-2)
        continue
    if "switch_mlp.up_proj" in k:
        continue
    if "switch_mlp.down_proj" in k:
        release[name.replace("switch_mlp.down_proj.weight", "experts.down_proj")] = v
        continue
    if k.endswith("input_mix_weight_down.weight") and v.shape[0] == args.hc_lowrank + args.hc_count:
        release[name] = v[: args.hc_lowrank]
        release[name.replace("input_mix_weight_down", "block_inject_weight")] = v[args.hc_lowrank:]
        continue
    if k.endswith(mtp._FOLD_ONE):
        v = v - 1.0
    release[name] = v
sane = mtp.sanitize(release)
missing = set(dict(flat)) - set(sane)
check("release names map onto every head parameter", not missing, sorted(missing)[:5])
head.load_weights(list(sane.items()), strict=True)
roundtrip = all(mx.allclose(dict(flat)[k].astype(mx.float32), sane[k].astype(mx.float32), atol=1e-2) for k in dict(flat))
check("fold, expert split and block inject invert the release layout", roundtrip)
draft = mtp.Qwen4MtpDraft(head, model)
emb = mx.random.normal((1, 3, args.hidden_size))
hid = mx.random.normal((1, 3, args.hc_count * args.hidden_size))
fused = head.fuse(emb, hid)
e = head.fc_embedding(head.pre_fc_norm_embedding(emb))
h = head.fc_hidden(head.pre_fc_norm_hidden(hid).reshape(1, 3, args.hc_count, args.hidden_size))
check("fusion = fc_embedding(norm(e)) added to fc_hidden of each normed stream",
      bool(mx.allclose(fused, (e[..., None, :] + h).reshape(1, 3, -1), atol=1e-4)))
model(mx.array([[1, 2, 3, 4]]), cache=model.make_cache())
check("MixerCapture taps [1, rows, hc * d]", taps.taps().shape == (1, 4, args.hc_count * args.hidden_size), taps.taps().shape)
dc = draft.make_cache()
out = draft._forward_hidden(draft._input_embed(mx.array([[1, 2, 3]])), taps.taps()[:, :3], dc)
logits = draft._lm_head_fn(out)
out2 = draft._forward_hidden(draft._input_embed(mx.array([[9]])), out[:, -1:], dc)
for entry in dc:
    entry.trim(1)
check("a chained step runs and trims on the head's cache",
      logits.shape == (1, 3, args.vocab_size) and out2.shape == (1, 1, args.hc_count * args.hidden_size)
      and dc[0][0].offset == 3)

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
