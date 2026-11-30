#!/usr/bin/env python3
"""Runner test for the Gemma 4 assistant draft (patch 066, issue #29).

A tiny random mlx-vlm Gemma 4 language model (sliding-window and
full-attention layers, window of 8 so it wraps inside the test) and a tiny
random assistant saved to disk; no server, no download.

  1. ``WindowedAttentionKVCache.trim``: cutting rows of the chunk just
     appended leaves the cache a fresh one reaches by appending the kept rows.
  2. Loading: ``SGLANG_MLX_DSPARK_DRAFT`` pointing at an assistant directory
     loads it on the regular runner, reads the last full and last sliding
     layer, and turns on lookup decode over windowed caches.
  3. The capture records the final norm's output; a context holds the newest
     committed position's hidden state and proposes from the request's keys
     and values.
  4. Real drafts: a random assistant is mostly wrong; decode returns the
     ordinary loop's greedy tokens.
  5. Oracle drafts: proposals replaced by the reference tokens with planned
     errors; tokens are the ordinary loop's, drafts are kept, nothing is
     replayed (wrong rows are cut from the windowed caches).
  6. Steps shared with another request pause lookup decode and keep the
     tokens; a context restarts after positions it was not given.

  python scripts/eval/test_gemma_mtp_draft_unit.py   (sglang-0523 env)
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

from mlx.utils import tree_flatten, tree_map_with_path  # noqa: E402
from mlx_vlm.models.gemma4 import language as gemma  # noqa: E402
from mlx_vlm.models.gemma4.config import TextConfig  # noqa: E402
from mlx_vlm.speculative.drafters.gemma4_assistant.config import (  # noqa: E402
    Gemma4AssistantConfig,
)
from mlx_vlm.speculative.drafters.gemma4_assistant.gemma4_assistant import (  # noqa: E402
    Gemma4AssistantDraftModel,
)

from sglang.srt.hardware_backend.mlx import gemma_mtp_draft as gm  # noqa: E402
from sglang.srt.hardware_backend.mlx import model_runner as mr  # noqa: E402
from sglang.srt.hardware_backend.mlx.aot import MlxAOTKernelSet  # noqa: E402
from sglang.srt.hardware_backend.mlx.kv_cache.attention_kv_cache import (  # noqa: E402
    WindowedAttentionKVCache,
)
from sglang.srt.hardware_backend.mlx.kv_cache.layout import MlxModelCacheLayout  # noqa: E402
from sglang.srt.hardware_backend.mlx.kv_cache.model_patching import (  # noqa: E402
    find_attention_layers,
    get_layer_window_sizes,
    patch_model_attention,
)
from sglang.srt.hardware_backend.mlx.sdpa_blocks import SdpaBlockLadder  # noqa: E402

STEPS = 24
WINDOW = 8
VOCAB = 211
LAYER_TYPES = ["sliding_attention", "sliding_attention", "full_attention"] * 2
TARGET = dict(
    hidden_size=96, num_hidden_layers=6, intermediate_size=192, num_attention_heads=4,
    head_dim=16, global_head_dim=32, num_key_value_heads=2, num_global_key_value_heads=1,
    num_kv_shared_layers=0, vocab_size=VOCAB, vocab_size_per_layer_input=VOCAB,
    hidden_size_per_layer_input=0, sliding_window=WINDOW, attention_k_eq_v=True,
    layer_types=LAYER_TYPES, use_double_wide_mlp=False, max_position_embeddings=4096,
)
ASSISTANT = dict(
    TARGET, hidden_size=48, num_hidden_layers=2, intermediate_size=96,
    layer_types=["sliding_attention", "full_attention"], num_kv_shared_layers=2,
)


def widen(model):
    model.update(tree_map_with_path(lambda _, v: v * 4.0 if v.ndim >= 2 else v, model.parameters()))
    model.set_dtype(mx.float32)
    model.eval()
    mx.eval(model.parameters())
    return model


def make_runner(seed=7):
    mx.random.seed(seed)
    lm = widen(gemma.LanguageModel(TextConfig(**TARGET)))
    vlm = tiny.TinyVLM(lm)
    vlm._vlm = vlm  # the runner's shim keeps the wrapped model there
    patch_model_attention(vlm)
    layers, attrs = find_attention_layers(vlm)
    r = mr.MlxModelRunner.__new__(mr.MlxModelRunner)
    r.model = vlm
    r.is_vlm = True
    r._cache_layout = MlxModelCacheLayout.from_attention_discovery(
        layers, attrs, layer_window_sizes=get_layer_window_sizes(vlm)
    )
    r._max_seq_len = 256
    r._sdpa_block_ladder = SdpaBlockLadder(False)
    r._aot_kernels = MlxAOTKernelSet()
    r._attention_kv_pool = None
    r._req_pool_idx = {}
    r._req_to_token_pool = None
    r._req_rope_delta = {}
    r._req_position_delta = {}
    r._attention_wrapper_batchable = False
    r._mrope_batched_decode = False
    lt.arm(r, hybrid=False)
    # As with the radix cache on: the sliding layers are snapshot state.
    r._snapshot_layer_indices = tuple(r._cache_layout.swa_attention_layer_indices)
    r._has_snapshot_state = True
    return r


def write_assistant(path, seed=3):
    cfg = {
        "model_type": "gemma4_assistant", "backbone_hidden_size": TARGET["hidden_size"],
        "use_ordered_embeddings": False, "tie_word_embeddings": True, "text_config": ASSISTANT,
    }
    with open(os.path.join(path, "config.json"), "w") as fh:
        json.dump(cfg, fh)
    mx.random.seed(seed)
    model = widen(Gemma4AssistantDraftModel(Gemma4AssistantConfig.from_dict(cfg)))
    mx.save_safetensors(os.path.join(path, "model.safetensors"), dict(tree_flatten(model.parameters())))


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
    r._dspark_commit(rid, 0)  # prefill's hidden states, as _forward_lazy_token commits them


def decode(r, rid, ids, steps=STEPS):
    admit(r, rid, ids)
    out = [r._req_token_ids[rid][-1]]
    for _ in range(steps):
        _, toks = lt.step(r, [rid])
        out.append(toks[0])
    return out, r._lookup_state.get(rid)


def chunk(n, seed):
    k = mx.random.normal((1, 2, n, 4), key=mx.random.key(seed))
    return k, k + 1


def test_trim():
    print("1. windowed cache trim")
    for first, rows, cut in ((5, 3, 2), (8, 4, 4), (20, 3, 1), (9, 9, 5), (30, 2, 0)):
        live, want = WindowedAttentionKVCache(WINDOW), WindowedAttentionKVCache(WINDOW)
        k0, v0 = chunk(first, 1)
        k1, v1 = chunk(rows, 2)
        for cache in (live, want):
            cache.update_and_fetch(k0, v0)
        live.update_and_fetch(k1, v1)
        live.trim(cut)
        if rows - cut:
            want.update_and_fetch(k1[:, :, : rows - cut], v1[:, :, : rows - cut])
        k2, v2 = chunk(3, 3)  # and the caches keep agreeing as they advance
        a, b = live.update_and_fetch(k2, v2), want.update_and_fetch(k2, v2)
        check(
            f"{first} + {rows} rows, {cut} cut: the cache equals one that appended the kept rows",
            live.offset == want.offset
            and all(bool(mx.array_equal(x[:, :, -WINDOW:], y[:, :, -WINDOW:])) for x, y in zip(a, b))
            and all(bool(mx.array_equal(x, y)) for x, y in zip(live.get_kv(WINDOW), want.get_kv(WINDOW))),
            (live.offset, want.offset),
        )


def main():
    test_trim()
    r = make_runner()
    rng = np.random.default_rng(0)
    ids = [int(t) for t in rng.integers(0, 200, 23)]
    ref, _ = lt.reference(r, "ref", ids, steps=STEPS)

    print("2. loading")
    with tempfile.TemporaryDirectory() as tmp:
        write_assistant(tmp)
        check("the directory is recognised as an assistant draft", gm.is_gemma_assistant(tmp))
        load(r, tmp)
        check("two drafts per step by default", r._dspark_drafts == 2 and r._lookup_rows == 3)
        load(r, tmp, drafts=4)
    full, swa, window = r._mtp_kv_layers
    check("the assistant loads on the regular runner", isinstance(r._dspark, Gemma4AssistantDraftModel))
    check("it reads the last full and the last sliding layer", (full, swa, window) == (5, 4, WINDOW), r._mtp_kv_layers)
    check("lookup decode runs on windowed caches", r._lookup_trims_windows and r._lookup_rows == 5)

    print("3. capture and context")
    ref2, _ = lt.reference(r, "ref2", ids, steps=4)
    check("capturing leaves the target's tokens unchanged", ref2 == ref[:5])
    check("the capture holds [1, rows, hidden]", tuple(r._dspark_capture.taps().shape) == (1, 1, TARGET["hidden_size"]))
    admit(r, "c", ids)
    ctx = r._dspark_ctx["c"]
    kv = r._mtp_shared_kv("c")
    check("the context is committed through the prompt", ctx.fed == len(ids), ctx.fed)
    check("full keys cover the prompt, sliding keys the window",
          kv["full_attention"][0].shape[2] == len(ids) and kv["sliding_attention"][0].shape[2] == WINDOW,
          (kv["full_attention"][0].shape, kv["sliding_attention"][0].shape))
    drafts = ctx.propose(ref[0], 4)
    check("a context proposes the count asked for", len(drafts) == 4 and all(0 <= t < VOCAB for t in drafts), drafts)
    lt.drop(r, "c")

    print("4. real drafts")
    out, state = decode(r, "a", ids)
    check("decode returns the ordinary loop's greedy tokens", out == ref, (out, ref))
    check("drafting forwards ran", state is not None and state.draft_forward_ct > 0,
          None if state is None else state.summary())
    check("nothing is replayed", state.replay_row_ct == 0, state.summary())
    lt.drop(r, "a")

    print("5. oracle drafts")
    n_prompt = len(ids)

    def oracle(pattern):
        calls = [0]

        def propose(self, anchor, count, *, confidence=False):
            plan = pattern[calls[0] % len(pattern)]
            calls[0] += 1
            k = self.fed + 1 - n_prompt  # anchor follows position fed - 1: next token index
            draft = list(ref[k : k + count])
            if isinstance(plan, int) and plan < len(draft):
                draft[plan:] = [(t + 1) % 200 for t in draft[plan:]]
            return draft

        return mock.patch.object(gm.GemmaMtpContext, "propose", propose)

    for pattern in ([None], [2, None, 0], [None, 1], [0], [3, 1]):
        with oracle(pattern):
            out, state = decode(r, "o", ids)
        check(f"pattern {pattern}: tokens are the ordinary loop's", out == ref, (out, ref))
        if pattern != [0]:
            check(f"pattern {pattern}: drafts are kept", state.correct_draft_ct > 0, state.summary())
        check(f"pattern {pattern}: nothing is replayed",
              state.replay_row_ct == 0 and state.replay_forward_ct == 0, state.summary())
        lt.drop(r, "o")

    print("6. sharing steps, and a gap")
    with oracle([None, 1]):
        admit(r, "p", ids)
        admit(r, "q", ids[::-1])
        out = [r._req_token_ids["p"][-1]]
        for i in range(STEPS):
            # Two steps are shared with another request: lookup decode pauses.
            _, toks = lt.step(r, ["p", "q"] if i in (5, 11) else ["p"])
            out.append(toks[0])
        check("tokens are the ordinary loop's across two shared steps", out == ref, (out, ref))
        state = r._lookup_state.get("p")
        check("drafting resumed after the shared steps",
              state is not None and state.correct_draft_ct > 0, None if state is None else state.summary())
        ctx = r._dspark_ctx["p"]
        fed = ctx.fed
        r._dspark_commit("p", fed + 3, mx.zeros((1, 2, TARGET["hidden_size"])))
        check("a context restarts after positions it was not given",
              r._dspark_ctx["p"] is not ctx and r._dspark_ctx["p"].fed == fed + 5, r._dspark_ctx["p"].fed)
    lt.drop(r, "p")
    lt.drop(r, "q")

    print(f"\n{'ALL PASS' if not tiny.FAILS else 'FAILED: ' + ', '.join(tiny.FAILS)}")
    sys.exit(1 if tiny.FAILS else 0)


if __name__ == "__main__":
    main()
