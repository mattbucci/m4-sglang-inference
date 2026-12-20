#!/usr/bin/env python3
"""Runner test for the Qwen3.5-family MTP head as a draft (patch 067, issue #29).

A tiny random mlx-vlm Qwen3.5 language model (DeltaNet plus attention) and a
tiny random MTP head saved to disk the way mlx-vlm's split script writes it;
no server, no download.

  1. Loading: ``SGLANG_MLX_DSPARK_DRAFT`` pointing at a ``qwen3_5_mtp``
     directory loads the head on the regular runner, two drafts by default.
  2. Context: hidden states are held until their next tokens are known; a
     proposal feeds them, drafts, and the next proposal drops what the head
     fed from its own guesses.
  3. Real drafts: a random head is mostly wrong; decode returns the ordinary
     loop's greedy tokens.
  4. Oracle drafts with planned errors: tokens are the ordinary loop's,
     drafts are kept, nothing is replayed.
  5. Steps shared with another request, then drafting again.
  6. Requests keep their own head state.
  7. Lazy drafts (patch 093): the same proposals as an array; decode returns the
     ordinary loop's tokens, a drafted stop token is cut when read.

  python scripts/eval/test_qwen_mtp_draft_unit.py   (sglang-100 env)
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
from mlx_vlm.speculative.drafters.qwen3_5_mtp.config import Qwen3_5MTPConfig  # noqa: E402
from mlx_vlm.speculative.drafters.qwen3_5_mtp.qwen3_5_mtp import (  # noqa: E402
    Qwen3_5MTPDraftModel,
)

from sglang.srt.hardware_backend.mlx import qwen_mtp_draft as qm  # noqa: E402

STEPS = 24
TEXT = dict(
    model_type="qwen3_5_text", hidden_size=96, intermediate_size=192, linear_num_value_heads=8,
    linear_num_key_heads=4, linear_key_head_dim=32, linear_value_head_dim=32, linear_conv_kernel_dim=4,
    num_hidden_layers=8, num_attention_heads=3, rms_norm_eps=1e-6, vocab_size=211, num_key_value_heads=1,
    max_position_embeddings=4096, head_dim=32, full_attention_interval=4, mtp_num_hidden_layers=1,
    rope_parameters={"type": "default", "mrope_section": [3, 3, 2], "rope_theta": 100.0,
                     "partial_rotary_factor": 0.5},
)


def write_head(path, seed=3):
    cfg = {"model_type": "qwen3_5_mtp", "block_size": 3, "tie_word_embeddings": True, "text_config": TEXT}
    with open(os.path.join(path, "config.json"), "w") as fh:
        json.dump(cfg, fh)
    mx.random.seed(seed)
    model = Qwen3_5MTPDraftModel(Qwen3_5MTPConfig.from_dict(cfg))
    model.update(tree_map_with_path(lambda _, v: v * 4.0 if v.ndim >= 2 else v, model.parameters()))
    model.set_dtype(mx.float32)
    mx.save_safetensors(os.path.join(path, "model.safetensors"), dict(tree_flatten(model.parameters())),
                        metadata={"format": "mlx"})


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


def lazy_drafts(r, ids, ref):
    """SGLANG_MLX_LAZY_DRAFTS: proposals stay on the GPU until finalize."""
    admit(r, "z", ids)
    eager = r._dspark_ctx["z"]
    twin = qm.QwenMtpContext(r._dspark)
    twin.commit(mx.concatenate(eager.held, axis=1), 0)
    stream = ids + [ref[0]]
    want = eager.propose_stream(stream, 3)
    got = twin.propose_lazy(stream, 3)
    check("lazy proposals are the eager ones", got.tolist()[0] == want and got.dtype == mx.int32
          and (twin.position, twin.guessed) == (eager.position, eager.guessed), (got.tolist(), want))
    for ctx in (eager, twin):
        ctx.commit(mx.zeros((1, 2, TEXT["hidden_size"])), len(ids))
    want = eager.propose_stream(stream + [5, 6], 2)
    got = twin.propose_lazy(stream + [5, 6], 2)
    check("the next lazy proposal drops last round's guesses as the eager one does",
          got.tolist()[0] == want and (twin.position, twin.guessed) == (eager.position, eager.guessed))
    check("a stream past the committed position gets no lazy proposal", twin.propose_lazy(stream + [1], 3) is None)
    lt.drop(r, "z")

    r._lazy_drafts = True
    try:
        out, state = decode(r, "l", ids)
        check("lazy drafts: decode returns the ordinary loop's greedy tokens", out == ref, (out, ref))
        check("lazy drafts: drafting forwards ran", state is not None and state.draft_forward_ct > 0,
              None if state is None else state.summary())
        lt.drop(r, "l")

        n_prompt = len(ids)

        def oracle(pattern, stop=None):
            calls = [0]

            def propose_lazy(self, stream, count):
                plan = pattern[calls[0] % len(pattern)]
                calls[0] += 1
                k = len(stream) - n_prompt
                draft = list(ref[k : k + count])
                if isinstance(plan, int) and plan < len(draft):
                    draft[plan:] = [(t + 1) % 200 for t in draft[plan:]]
                return mx.array([draft], dtype=mx.int32) if draft else None

            return mock.patch.object(qm.QwenMtpContext, "propose_lazy", propose_lazy)

        for pattern in ([None], [2, None, 0], [0], [3, 1]):
            with oracle(pattern):
                out, state = decode(r, "o", ids)
            check(f"lazy pattern {pattern}: tokens are the ordinary loop's", out == ref, (out, ref))
            if pattern != [0]:
                check(f"lazy pattern {pattern}: drafts are kept", state.correct_draft_ct > 0, state.summary())
            check(f"lazy pattern {pattern}: nothing is replayed", state.replay_row_ct == 0, state.summary())
            lt.drop(r, "o")

        # A lazy draft is cut at a stop token when it is read, as clip cuts a host draft.
        stop_at = ref[9]
        first = ref.index(stop_at)
        lt.admit(r, "s", ids, stop=[stop_at])
        r._dspark_commit("s", 0)
        out = [r._req_token_ids["s"][-1]]
        with oracle([None]):
            for _ in range(first):
                _, toks = lt.step(r, ["s"])
                out.append(toks[0])
        state = r._lookup_state.get("s")
        check("lazy drafts: no token past a drafted stop token enters the stream",
              out == ref[: first + 1] and len(state.stream) <= n_prompt + first + 1,
              f"stop token at output {first}, stream holds {len(state.stream) - n_prompt} outputs")
        lt.drop(r, "s")

        # Penalties read the drafts on the host: such a request proposes eagerly.
        from sglang.srt.hardware_backend.mlx.sampling import draft_penalty

        calls = []
        admit(r, "p", ids)
        spec = draft_penalty(output_ids=[ref[0]], frequency=0.0, presence=0.5, repetition=1.0, min_new_tokens=0)
        vocab = TEXT["vocab_size"]
        r._req_penalties = {}
        r.set_request_penalties({"p": (mx.zeros((vocab,)), None, spec)})
        with mock.patch.object(qm.QwenMtpContext, "propose_lazy", lambda *a: calls.append(1)):
            lt.step(r, ["p"])
        state = r._lookup_state.get("p")
        check("a penalized request proposes on the host", not calls and state is not None and state.draft_forward_ct == 1,
              (calls, None if state is None else state.summary()))
        r.set_request_penalties({"p": None})
        lt.drop(r, "p")
    finally:
        r._lazy_drafts = False


def main():
    lm = tiny.make_lm()
    r = lt.arm(tiny.make_runner(lm), hybrid=True)
    r.model._vlm = r.model  # the runner's shim keeps the wrapped model there
    rng = np.random.default_rng(0)
    ids = [int(t) for t in rng.integers(0, 200, 23)]
    ref, _ = lt.reference(r, "ref", ids, steps=STEPS)

    print("1. loading")
    with tempfile.TemporaryDirectory() as tmp:
        write_head(tmp)
        check("the directory is recognised as an MTP head", qm.is_qwen_mtp(tmp))
        load(r, tmp)
        check("two drafts per step by default", r._dspark_drafts == 2 and r._lookup_rows == 3)
        load(r, tmp, drafts=4)
    check("the head loads on the regular runner", isinstance(r._dspark, Qwen3_5MTPDraftModel))
    check("contexts are the MTP kind", r._dspark_context_cls is qm.QwenMtpContext and r._lookup_rows == 5)
    r._maybe_capture_gdn_states()
    check("wrong drafts cut the DeltaNet states", r._gdn_capture is not None)

    print("2. context")
    ref2, _ = lt.reference(r, "ref2", ids, steps=4)
    check("capturing leaves the target's tokens unchanged", ref2 == ref[:5])
    admit(r, "c", ids)
    ctx = r._dspark_ctx["c"]
    check("the prompt's hidden states are held, not fed", ctx.fed == len(ids) and ctx.position == 0 and ctx.held)
    stream = ids + [ref[0]]
    early = qm.QwenMtpContext(r._dspark)
    taps = mx.concatenate(ctx.held, axis=1)
    cut = len(ids) // 2
    early.commit(taps[:, :cut], 0)
    early.feed_prompt(ids[:cut], 0)
    check("a prompt chunk feeds all but its last position", early.position == cut - 1 and early.held[0].shape[1] == 1,
          early.position)
    early.commit(taps[:, cut:], cut)
    early.feed_prompt(ids[cut:], cut)
    check("the next chunk feeds through the one before the prompt's last", early.position == len(ids) - 1, early.position)
    drafts = ctx.propose_stream(stream, 3)
    check("a prompt fed during prefill drafts the same tokens", early.propose_stream(stream, 3) == drafts)
    r._lookup_forget("c", keep_prompt_draft=True)
    check("a new prefill chunk keeps the head's context", r._dspark_ctx.get("c") is ctx)
    r._dspark_ctx["c"] = ctx
    check("a proposal feeds the held positions and drafts", len(drafts) == 3 and ctx.position == len(ids) + 2
          and not ctx.held and ctx.guessed == 2, (drafts, ctx.position, ctx.guessed))
    check("the head cache holds one entry per position fed", ctx.cache[0].offset == ctx.position, ctx.cache[0].offset)
    check("a stream that does not end at the committed position gets nothing", ctx.propose_stream(stream + [1], 3) == [])
    ctx.commit(mx.zeros((1, 2, TEXT["hidden_size"])), len(ids))
    again = ctx.propose_stream(stream + [5, 6], 2)
    check("the next proposal drops the guessed entries and feeds the real ones",
          len(again) == 2 and ctx.position == len(ids) + 2 + 1 and ctx.guessed == 1, (ctx.position, ctx.guessed))
    lt.drop(r, "c")

    print("3. real drafts")
    out, state = decode(r, "a", ids)
    check("decode returns the ordinary loop's greedy tokens", out == ref, (out, ref))
    check("drafting forwards ran", state is not None and state.draft_forward_ct > 0,
          None if state is None else state.summary())
    lt.drop(r, "a")

    print("4. oracle drafts")
    n_prompt = len(ids)

    def oracle(pattern):
        calls = [0]

        def propose_stream(self, stream, count):
            plan = pattern[calls[0] % len(pattern)]
            calls[0] += 1
            k = len(stream) - n_prompt
            draft = list(ref[k : k + count])
            if isinstance(plan, int) and plan < len(draft):
                draft[plan:] = [(t + 1) % 200 for t in draft[plan:]]
            return draft

        return mock.patch.object(qm.QwenMtpContext, "propose_stream", propose_stream)

    for pattern in ([None], [2, None, 0], [None, 1], [0], [3, 1]):
        with oracle(pattern):
            out, state = decode(r, "o", ids)
        check(f"pattern {pattern}: tokens are the ordinary loop's", out == ref, (out, ref))
        if pattern != [0]:
            check(f"pattern {pattern}: drafts are kept", state.correct_draft_ct > 0, state.summary())
        check(f"pattern {pattern}: nothing is replayed", state.replay_row_ct == 0, state.summary())
        lt.drop(r, "o")

    print("5. shared steps")
    admit(r, "p", ids)
    admit(r, "q", ids[::-1])
    out = [r._req_token_ids["p"][-1]]
    for i in range(STEPS):
        _, toks = lt.step(r, ["p", "q"] if i in (5, 11) else ["p"])
        out.append(toks[0])
    check("tokens are the ordinary loop's across two shared steps", out == ref, (out, ref))
    state = r._lookup_state.get("p")
    check("drafting resumed after the shared steps", state is not None and state.draft_forward_ct > 0,
          None if state is None else state.summary())

    print("6. requests keep their own head state")
    check("two requests hold different head caches",
          r._dspark_ctx["p"].cache[0] is not r._dspark_ctx["q"].cache[0]
          and r._dspark_ctx["p"].fed != r._dspark_ctx["q"].fed)
    lt.drop(r, "p")
    lt.drop(r, "q")

    print("7. lazy drafts (patch 093)")
    lazy_drafts(r, ids, ref)

    print(f"\n{'ALL PASS' if not tiny.FAILS else 'FAILED: ' + ', '.join(tiny.FAILS)}")
    sys.exit(1 if tiny.FAILS else 0)


if __name__ == "__main__":
    main()
