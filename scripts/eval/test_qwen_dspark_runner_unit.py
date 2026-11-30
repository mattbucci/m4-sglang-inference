#!/usr/bin/env python3
"""Runner test for the speculators-format DSpark draft on a hybrid (issue #29).

A tiny random mlx-vlm Qwen3.5 language model (DeltaNet plus attention, the
hybrid rollback) and a tiny random speculators DSpark draft saved to disk; no
server, no download. ``SGLANG_MLX_DSPARK_DRAFT`` pointing at a speculators
directory loads the draft on the regular runner (not native cache mode):

  1. Loading: the draft binds the target's embedding and LM head, taps the
     layers one below the speculators ids, and verify rows are the anchor
     plus ``block_size`` drafts.
  2. Taps: the capture leaves the target's logits unchanged and records the
     listed layers' outputs.
  3. Real drafts: a random draft is mostly wrong; decode returns the ordinary
     loop's greedy tokens, drafting forwards run, and the draft context is
     fed through every committed position.
  4. Oracle drafts: the draft's proposals replaced by the reference tokens
     with planned errors; the tokens are still the ordinary loop's and drafts
     are kept, both when a missed forward restarts and replays what it kept
     and when the GatedDeltaNet states are cut at the last kept row (patch
     065, nothing replayed).
  5. A context that starts after a prefix-cache hit drafts.

  python scripts/eval/test_qwen_dspark_runner_unit.py   (sglang-0523 env)
"""
import json
import os
import sys
import tempfile
from unittest import mock

import numpy as np

import test_lookup_decode_unit as lt
import tiny_mrope_model as tiny
from tiny_mrope_model import check, mx

from mlx.utils import tree_flatten  # noqa: E402

from sglang.srt.hardware_backend.mlx import qwen_dspark_draft as qd  # noqa: E402

STEPS = 24
BLOCK = 4


def write_draft(path, seed=3):
    cfg = {
        "speculators_model_type": "dspark", "aux_hidden_state_layer_ids": [2, 6], "block_size": BLOCK,
        "markov_head_type": "vanilla", "markov_rank": 8, "mask_token_id": 210, "sample_from_anchor": True,
        "sliding_window_non_causal": False, "enable_confidence_head": True,
        "transformer_layer_config": {
            "hidden_size": 96, "num_hidden_layers": 2, "num_attention_heads": 3, "num_key_value_heads": 1,
            "head_dim": 32, "intermediate_size": 192, "rms_norm_eps": 1e-6, "sliding_window": 16,
            "vocab_size": 211, "layer_types": ["sliding_attention"] * 2,
            "rope_parameters": {"rope_theta": 1e7, "partial_rotary_factor": 1.0},
        },
    }
    with open(os.path.join(path, "config.json"), "w") as fh:
        json.dump(cfg, fh)
    model = qd.QwenDSparkDraft(qd.QwenDSparkConfig(cfg))
    rng = np.random.default_rng(seed)
    weights = {}
    for name, value in tree_flatten(model.parameters()):
        arr = rng.normal(0, 0.2, value.shape).astype(np.float32)
        if "norm" in name:
            arr = np.ones(value.shape, np.float32)
        weights[name] = mx.array(arr)
    mx.save_safetensors(os.path.join(path, "model.safetensors"), weights)


def load(r, draft_dir, drafts=None):
    r._dspark, r._dspark_ctx, r._dspark_policy = None, {}, None
    os.environ["SGLANG_MLX_DSPARK_DRAFT"] = draft_dir
    if drafts:
        os.environ["SGLANG_MLX_DSPARK_DRAFTS"] = str(drafts)
    try:
        r._maybe_load_dspark()
    finally:
        os.environ.pop("SGLANG_MLX_DSPARK_DRAFT")
        os.environ.pop("SGLANG_MLX_DSPARK_DRAFTS", None)


def admit(r, rid, ids):
    lt.admit(r, rid, ids)
    r._dspark_commit(rid, 0)  # prefill's taps, as _forward_lazy_token commits them


def decode(r, rid, ids, steps=STEPS):
    admit(r, rid, ids)
    out = [r._req_token_ids[rid][-1]]
    for _ in range(steps):
        _, toks = lt.step(r, [rid])
        out.append(toks[0])
    return out, r._lookup_state.get(rid)


def main():
    r = lt.arm(tiny.make_runner(tiny.make_lm()), hybrid=True)
    rng = np.random.default_rng(0)
    ids = [int(t) for t in rng.integers(0, 200, 23)]
    ref, _ = lt.reference(r, "ref", ids, steps=STEPS)

    print("1. loading")
    with tempfile.TemporaryDirectory() as tmp:
        write_draft(tmp)
        load(r, tmp)
        check("two drafts per step by default", r._dspark_drafts == 2, r._dspark_drafts)
        load(r, tmp, drafts=BLOCK)
    check("the speculators draft loads on the regular runner", isinstance(r._dspark, qd.QwenDSparkDraft))
    check("taps after layers one below the speculators ids", r._dspark_capture.order == [1, 5])
    check("verify rows are the anchor plus block_size drafts", r._lookup_rows == BLOCK + 1 and r._dspark_drafts == BLOCK)
    check("contexts are the speculators kind", r._dspark_context_cls is qd.QwenDSparkContext)

    print("2. taps")
    ref2, _ = lt.reference(r, "ref2", ids, steps=4)
    check("capturing leaves the target's tokens unchanged", ref2 == ref[:5])
    taps = r._dspark_capture.taps()
    check("taps are [1, rows, 2 * hidden]", tuple(taps.shape) == (1, 1, 2 * 96), taps.shape)

    print("3. real drafts")
    out, state = decode(r, "a", ids)
    check("decode returns the ordinary loop's greedy tokens", out == ref, (out, ref))
    check("drafting forwards ran", state is not None and state.draft_forward_ct > 0,
          None if state is None else state.summary())
    ctx = r._dspark_ctx.get("a")
    check("the draft context is fed through the committed positions",
          ctx is not None and ctx.fed >= len(ids) + STEPS - BLOCK - 1, None if ctx is None else ctx.fed)
    lt.drop(r, "a")

    print("4. oracle drafts")
    n_prompt = len(ids)
    for cut in (False, True):
        r._gdn_capture = None
        if cut:
            r._maybe_capture_gdn_states()
            check("the state capture covers every recurrent layer",
                  r._gdn_capture is not None
                  and r._gdn_capture.layer_indices == tuple(r._snapshot_layer_indices))
        how = "cut" if cut else "replay"
        for pattern in ([None], [2, None, 0], [None, 1], [0], [3, 1]):
            calls = [0]

            def propose(self, anchor, count, *, confidence=False, _pattern=pattern, _calls=calls):
                plan = _pattern[_calls[0] % len(_pattern)]
                _calls[0] += 1
                k = self.fed + 1 - n_prompt  # anchor sits at position fed: next token index
                draft = list(ref[k : k + count])
                if isinstance(plan, int) and plan < len(draft):
                    draft[plan:] = [(t + 1) % 200 for t in draft[plan:]]
                return draft

            with mock.patch.object(qd.QwenDSparkContext, "propose", propose):
                out, state = decode(r, "o", ids)
            check(f"{how}, pattern {pattern}: tokens are the ordinary loop's", out == ref, (out, ref))
            if pattern != [0]:
                check(f"{how}, pattern {pattern}: drafts are kept", state.correct_draft_ct > 0, state.summary())
            if cut:
                check(f"{how}, pattern {pattern}: nothing is replayed",
                      state.replay_row_ct == 0 and state.replay_forward_ct == 0, state.summary())
            elif pattern not in ([None], [0]):
                check(f"{how}, pattern {pattern}: the hybrid replays what a missed forward kept",
                      state.replay_row_ct > 0, state.summary())
            lt.drop(r, "o")
    out, state = decode(r, "real", ids)
    check("cut, real drafts: tokens are the ordinary loop's", out == ref, (out, ref))
    lt.drop(r, "real")

    print("5. a context after a prefix-cache hit")
    late = r._dspark_context_cls(r._dspark)
    r._dspark_capture.captured.clear()
    lt.reference(r, "warm", ids, steps=1)
    late.commit(r._dspark_capture.taps(), len(ids))
    check("a context starting mid-sequence drafts", len(late.propose(ref[1], BLOCK)) == BLOCK)

    print(f"\n{'ALL PASS' if not tiny.FAILS else 'FAILED: ' + ', '.join(tiny.FAILS)}")
    sys.exit(1 if tiny.FAILS else 0)


if __name__ == "__main__":
    main()
