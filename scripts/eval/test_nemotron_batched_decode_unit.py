#!/usr/bin/env python3
"""Unit test for batched decode on NemotronH (issue #48).

A tiny random NemotronH (Mamba2 + position-free attention + MoE + MLP blocks)
on the Metal device; no server, no download. NemotronH attention has neither
``rope`` nor ``rotary_emb``, so the runner decoded a step of several requests
one forward per request. With ``SGLANG_MLX_BATCH_NOPE_DECODE=1`` a step of two
or more requests runs layer by layer as one forward: attention through the
wrapper's no-rotation branch, Mamba2 blocks on merged ArraysCache state split
back per row, MoE / MLP blocks on the whole batch.

  1. Routing: only with the flag, only for two or more requests.
  2. Batched steps of 2 and 3 requests of unequal length against each
     request's solo decode, for several steps, including a request leaving.
  3. The Mamba2 state each request carries after batched steps equals the
     state after solo steps.

  python scripts/eval/test_nemotron_batched_decode_unit.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "components", "sglang", "python"))

import mlx.core as mx  # noqa: E402
import numpy as np  # noqa: E402
from mlx_lm.models import nemotron_h  # noqa: E402

from sglang.srt.hardware_backend.mlx import model_runner as mr  # noqa: E402
from sglang.srt.hardware_backend.mlx.aot import MlxAOTKernelSet  # noqa: E402
from sglang.srt.hardware_backend.mlx.kv_cache import (  # noqa: E402
    find_attention_layers,
    patch_model_attention,
)
from sglang.srt.hardware_backend.mlx.kv_cache.layout import MlxModelCacheLayout  # noqa: E402
from sglang.srt.hardware_backend.mlx.sdpa_blocks import SdpaBlockLadder  # noqa: E402

fails: list[str] = []
count = 0
TOL = 2e-3
STEPS = 5


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


ARGS = dict(
    model_type="nemotron_h", vocab_size=128, hidden_size=64, intermediate_size=96,
    max_position_embeddings=4096, num_attention_heads=4, num_key_value_heads=2, attention_bias=False,
    mamba_num_heads=4, mamba_head_dim=16, mamba_proj_bias=False, ssm_state_size=64, conv_kernel=4,
    n_groups=2, mlp_bias=False, layer_norm_epsilon=1e-5, use_bias=False, use_conv_bias=True,
    hybrid_override_pattern=list("ME*-M*EM"), head_dim=16, moe_intermediate_size=32,
    moe_shared_expert_intermediate_size=32, n_group=1, n_routed_experts=4, n_shared_experts=1,
    topk_group=1, num_experts_per_tok=2, norm_topk_prob=True, routed_scaling_factor=1.0,
    time_step_limit=(0.0, float("inf")),
)


def make_runner(flag: bool):
    mx.random.seed(3)
    model = nemotron_h.Model(nemotron_h.ModelArgs.from_dict(ARGS))
    # mlx-lm's decode kernel splits the state dim over 32 lanes, so it must be a
    # multiple of 32 (NemotronH ships 128); 16 would leave the state unread.
    # Random init decays the SSM state to nothing in one step, so logits would
    # not see it; a slow decay (A = -exp(-2), dt near 0.7) makes history count.
    for layer in model.layers:
        if layer.block_type == "M":
            layer.mixer.A_log = mx.full(layer.mixer.A_log.shape, -2.0)
            layer.mixer.dt_bias = mx.zeros(layer.mixer.dt_bias.shape)
    mx.eval(model.parameters())
    patch_model_attention(model)
    layers, attrs = find_attention_layers(model)
    r = mr.MlxModelRunner.__new__(mr.MlxModelRunner)
    r.model = model
    r.is_vlm = False
    r._cache_layout = MlxModelCacheLayout.from_attention_discovery(layers, attrs)
    r._maybe_adapt_compact_cache_model()
    r._max_seq_len = 256
    r._sdpa_block_ladder = SdpaBlockLadder(False)
    r._aot_kernels = MlxAOTKernelSet()
    r._attention_kv_pool = None
    r._req_pool_idx = {}
    r._req_to_token_pool = None
    r._req_rope_delta = {}
    r._req_position_delta = {}
    r._attention_wrapper_batchable = not r._native_cache_only and hasattr(
        r._attention_module_for_layer(r._cache_layout.first_attention_layer_index), "rope"
    )
    r._mrope_batched_decode = False
    first = r._attention_module_for_layer(r._cache_layout.first_attention_layer_index)
    os.environ["SGLANG_MLX_BATCH_NOPE_DECODE"] = "1" if flag else "0"
    r._position_free_batched_decode = bool(
        os.environ.get("SGLANG_MLX_BATCH_NOPE_DECODE") == "1"
        and not r._attention_wrapper_batchable
        and r._cache_layout.has_auxiliary_state
        and not hasattr(first, "rope")
        and not hasattr(first, "rotary_emb")
    )
    r._model_embed, r._model_norm, r._model_lm_head = r._extract_model_components()
    return r


def prefill(r, ids):
    cache = r._new_native_cache()
    logits = r.model(mx.array([ids], dtype=mx.int32), cache=cache)
    mx.eval(logits)
    return cache, int(np.array(logits[0, -1].astype(mx.float32)).argmax())


def step(r, caches, toks, rids):
    batch = mx.array(toks, dtype=mx.int32)[:, None]
    if r._batches_decode(len(rids)):
        logits = r._decode_with_hybrid_batching(caches, batch, rids)
    else:
        logits = r._decode_with_native_cache(caches, [batch[i : i + 1] for i in range(len(rids))], rids)
    mx.eval(logits)
    return np.array(logits.astype(mx.float32))


def mamba_states(r, cache):
    out = []
    for i, c in enumerate(cache):
        if getattr(r._cache_layout.layers[i], "block_type", None) == "M":
            out.extend(np.array(a.astype(mx.float32)) for a in mr.MlxModelRunner._cache_arrays(c))
    return out


def main():
    print("1. routing")
    r_off = make_runner(False)
    check("position-free attention is not wrapper-batchable", not r_off._attention_wrapper_batchable)
    check("without the flag no step batches", not r_off._batches_decode(3))
    r = make_runner(True)
    check("with the flag a step of 2+ batches", r._batches_decode(2) and r._batches_decode(3))
    check("a single request keeps the model's own forward", not r._batches_decode(1))

    rng = np.random.default_rng(1)
    prompts = {name: [int(t) for t in rng.integers(0, 120, n)] for name, n in (("a", 7), ("b", 19), ("c", 12))}

    # Solo reference per request.
    solo, solo_state = {}, {}
    for name, ids in prompts.items():
        cache, tok = prefill(r, ids)
        rows = []
        for _ in range(STEPS):
            row = step(r, [cache], [tok], [name])[0]
            rows.append(row)
            tok = int(row.argmax())
        solo[name] = rows
        solo_state[name] = mamba_states(r, cache)

    per_request = r._recurrent_bytes_per_request()
    # 3 Mamba2 blocks: conv (4 - 1) x (64 + 2 * 2 * 64) + state 4 x 16 x 64, float32.
    check("the pool sizer counts the Mamba2 state and skips cache-less blocks",
          per_request == 3 * (3 * 320 + 4 * 16 * 64) * 4, per_request)

    print("2. batched against solo")
    caches, toks, pos = {}, {}, {}
    for name, ids in prompts.items():
        caches[name], toks[name] = prefill(r, ids)
        pos[name] = 0
    worst = 0.0
    live = ["a", "b", "c"]
    for s in range(STEPS):
        if s == 3:
            live = ["a", "c"]  # b decodes its last steps alone
        out = step(r, [caches[n] for n in live], [toks[n] for n in live], live)
        for i, n in enumerate(live):
            worst = max(worst, float(np.abs(out[i] - solo[n][pos[n]]).max()))
            toks[n] = int(solo[n][pos[n]].argmax())  # teacher-force solo's tokens
            pos[n] += 1
        if s >= 3:
            row = step(r, [caches["b"]], [toks["b"]], ["b"])[0]
            worst = max(worst, float(np.abs(row - solo["b"][pos["b"]]).max()))
            toks["b"] = int(solo["b"][pos["b"]].argmax())
            pos["b"] += 1
    check("batched logits match solo through a membership change", worst < TOL, worst)

    print("3. Mamba2 state after batched steps")
    for name in prompts:
        got = mamba_states(r, caches[name])
        d = max(float(np.abs(a - b).max()) for a, b in zip(got, solo_state[name]))
        check(f"{name}: conv and SSM state equal solo", len(got) == len(solo_state[name]) and d < TOL, d)

    print(f"\n{count - len(fails)}/{count} passed")
    if fails:
        print("FAILED:", ", ".join(fails))
        sys.exit(1)


if __name__ == "__main__":
    main()
