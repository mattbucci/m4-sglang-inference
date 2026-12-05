#!/usr/bin/env python3
"""Unit test for patches 044 and 045 (mlx-lm package layout, Inkling 2 native caches).

Runs in either conda env; the Inkling sections need the `inkling2` env
(scripts/setup_inkling_env.sh, mlx-lm with ml-explore/mlx-lm#2086) and skip
elsewhere. No server, no download (a tiny random Inkling 2 is built in place).

  1. Layout: the backend's mlx-lm imports resolve under the installed layout
     (SwitchGLU module, Flint's model and MoE block, the causal-mask helper).
  2. Routing: an image-capable config goes to mlx_vlm when it has a module
     there, to mlx_lm when only mlx_lm builds it (Inkling 2), text configs to
     mlx_lm.
  3. Registry: AutoConfig resolves inkling2_loop through SGLang's registry and
     the `inkling2` tool parser is registered.
  4. Native caches: a looped Inkling 2 has no attention module the contract
     recognises, so the runner takes its 48-style cache list as is (one entry
     per layer visit), counts tokens from the first visit, refuses the radix
     cache, and a chunked prefill plus decode on those caches equals the
     model's own full forward.
  5. Prefix cache: an entry saved mid-prompt survives the saving request's in-place
     decode, serves a prompt that extends it like a cold run, and serves again.

  python scripts/eval/test_inkling2_native_cache_unit.py
"""
import importlib.util
import sys
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402

from sglang.srt.hardware_backend.mlx.kv_cache.model_patching import (  # noqa: E402
    find_attention_layers,
)
from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner  # noqa: E402
from sglang.srt.hardware_backend.mlx.moe import fused_flint_block, fused_swiglu  # noqa: E402

fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


HAS_INKLING = importlib.util.find_spec("mlx_lm.models.inkling2") is not None

print("1. layout")
switch_layers = fused_swiglu._switch_layers_module()
check("SwitchGLU module resolves", all(hasattr(switch_layers, n) for n in ("SwitchGLU", "_gather_sort", "_scatter_unsort")),
      switch_layers.__name__)
check("Flint model and MoE block resolve",
      fused_flint_block.FlintModel.__name__ == "FlintModel" and fused_flint_block.FlintSparseMoeBlock.__name__ == "SparseMoeBlock")
from sglang.srt.hardware_backend.mlx.kv_cache import attention_kv_cache  # noqa: E402

check("causal-mask helper resolves", callable(attention_kv_cache.create_causal_mask))

print("2. routing")
qwen36 = {"model_type": "qwen3_5_moe", "vision_config": {}}
inkling = {"model_type": "inkling2_loop", "vision_config": {}, "text_config": {}}
check("mlx_vlm checkpoint stays on mlx_vlm", not MlxModelRunner._mlx_lm_only_model_type(qwen36))
check("Inkling 2 goes to mlx_lm where mlx_lm builds it, else stays on mlx_vlm",
      MlxModelRunner._mlx_lm_only_model_type(inkling) == HAS_INKLING)
check("unknown image model stays on mlx_vlm", not MlxModelRunner._mlx_lm_only_model_type({"model_type": "no_such_model"}))

print("3. registry")
from sglang.srt.configs.all_configs import Inkling2LoopMMConfig  # noqa: E402
from sglang.srt.function_call.function_call_parser import FunctionCallParser  # noqa: E402

check("inkling2_loop config class registered", Inkling2LoopMMConfig.model_type == "inkling2_loop", Inkling2LoopMMConfig.model_type)
check("inkling2 tool parser registered", "inkling2" in FunctionCallParser.ToolCallParserEnum)

if not HAS_INKLING:
    print("4. native caches: SKIP (mlx-lm without Inkling 2; run in the inkling2 env)")
else:
    print("4. native caches")
    from mlx_lm.models import inkling2

    text = {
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
    mx.random.seed(0)
    model = inkling2.Model(inkling2.ModelArgs.from_dict({"model_type": "inkling2_loop", "text_config": text}))
    mx.eval(model.parameters())
    visits = len(model.make_cache())
    check("a looped model has a cache entry per layer visit", visits == 8 + 3 * 2, visits)
    try:
        find_attention_layers(model)
        discoverable = True
    except ValueError:
        discoverable = False
    check("no attention module the contract recognises", not discoverable)

    runner = object.__new__(MlxModelRunner)
    runner.model = model
    runner.disable_radix_cache = True
    check("native mode chosen without the radix cache", runner._attention_not_discoverable())
    runner.disable_radix_cache = False
    try:
        runner._attention_not_discoverable()
        refused = False
    except ValueError:
        refused = True
    check("the radix cache is refused with a clear error", refused)
    runner.disable_radix_cache = True
    runner._native_cache_only = True
    layout = runner._native_cache_layout()
    runner._cache_layout = layout
    check("layout: every visit is native state, no attention layers",
          layout.num_layers == visits and layout.has_auxiliary_state and layout.num_attention_layers == 0)
    check("no pool: the scheduler budget is fixed", runner._compute_pool_size(None) == 262144)

    prompt = mx.array([[3, 17, 5, 9, 44, 2, 61, 7, 13, 21, 34, 55]], dtype=mx.int32)
    full = model(prompt)
    cache = runner._new_native_cache()
    check("a request's cache is the model's own list", len(cache) == visits)
    first = model(prompt[:, :5], cache=cache)
    rest = model(prompt[:, 5:], cache=cache)
    check("tokens counted from the first visit", int(runner._first_attention_cache(cache).offset) == prompt.shape[1],
          runner._first_attention_cache(cache).offset)
    chunked = mx.concatenate([first, rest], axis=1)
    diff = float(mx.max(mx.abs(chunked.astype(mx.float32) - full.astype(mx.float32))))
    check("two prefill chunks on the native caches equal one forward", diff < 1e-3, diff)
    step = model(mx.array([[99]], dtype=mx.int32), cache=cache)
    ref = model(mx.concatenate([prompt, mx.array([[99]], dtype=mx.int32)], axis=1))[:, -1:]
    diff = float(mx.max(mx.abs(step.astype(mx.float32) - ref.astype(mx.float32))))
    check("a decode step on the native caches equals the full forward", diff < 1e-3, diff)

if HAS_INKLING:
    print("5. prefix cache")
    runner._dspark = None
    runner._dspark_ctx = {}
    long_prompt = mx.array([[(7 * i + 3) % 110 for i in range(30)]], dtype=mx.int32)
    cache = runner._new_native_cache()
    model(long_prompt[:, :20], cache=cache)
    runner._native_save_prefix("a", [int(t) for t in long_prompt[0, :20].tolist()], cache)
    # The saving request goes on: its rest, then one-token decode steps that rewrite
    # its rotating windows in place.
    model(long_prompt[:, 20:], cache=cache)
    for t in (5, 9, 17, 33):
        model(mx.array([[t]], dtype=mx.int32), cache=cache)
    full = [int(t) for t in long_prompt[0].tolist()] + [44, 45, 46]
    check("a prompt that extends the entry hits it", runner._native_prefix_hit(full) == 20)
    check("an equal prompt does not (its last logits are not kept)", runner._native_prefix_hit(full[:20]) == 0)
    check("a prompt that leaves the entry does not", runner._native_prefix_hit([1] + full[1:]) == 0)
    restored = runner._native_restore_prefix()
    hit_logits = model(mx.array([full[20:]], dtype=mx.int32), cache=restored)
    cold = runner._new_native_cache()
    cold_logits = model(mx.array([full], dtype=mx.int32), cache=cold)[:, 20:]
    d = float(mx.max(mx.abs(hit_logits.astype(mx.float32) - cold_logits.astype(mx.float32))))
    check("the rest of a prompt on the restored entry equals a cold run", d < 1e-3, d)
    again = runner._native_restore_prefix()
    again_logits = model(mx.array([full[20:]], dtype=mx.int32), cache=again)
    d2 = float(mx.max(mx.abs(again_logits.astype(mx.float32) - hit_logits.astype(mx.float32))))
    check("the entry survives a restored request and serves again", d2 < 1e-5, d2)

if HAS_INKLING:
    print("6. several entries")
    from sglang.srt.hardware_backend.mlx import native_prefix_cache as npc

    def fresh(max_gb=1.0, max_entries=16):
        runner._native_prefixes = npc.NativePrefixCache(max_bytes=int(max_gb * 1024**3), max_entries=max_entries)
        runner._native_req = {}
        runner._cache_pool = []
        runner._max_seq_len = 4096
        # The chunk forward, without the sampling path: last-position logits.
        runner._forward_lazy_token = lambda ids, cache, needs, rid, *a: (model(ids, cache=cache)[:, -1], None)

    def prefill(rid, prompt, chunk=8):
        """A prompt through the runner's native prefill path in chunks; its last logits and cache."""
        out = runner._native_prefill_start(
            req_id=rid, new_token_ids=prompt[:chunk], full_token_ids=prompt[:chunk], prompt_ids=prompt,
            req_pool_idx=0, required_len=None, needs_logits=True, logit_edit_row=None, logprob_spec=None,
        )
        cache, logits = out.cache, out.lazy_token
        for i in range(chunk, len(prompt), chunk):
            logits, _ = runner._native_chunk(rid, cache, prompt[i : i + chunk], True, None, None)
        mx.eval(logits)
        return logits, cache

    def cold(prompt):
        return model(mx.array([prompt], dtype=mx.int32))[:, -1]

    def close(a, b):
        return float(mx.max(mx.abs(a.astype(mx.float32) - b.astype(mx.float32)))) < 1e-3

    def kinds():
        return sorted((e.kind, len(e.tokens)) for e in runner._native_prefixes.entries)

    A = [(7 * i + 3) % 110 for i in range(60)]
    B = [(11 * i + 5) % 110 for i in range(52)]
    fresh()
    la, _ = prefill("a1", A)
    check("a cold prompt equals one forward", close(la, cold(A)))
    check("it leaves a tail entry and chunk ends on a doubling grid",
          kinds() == [("grid", 8), ("grid", 16), ("grid", 32), ("tail", 60 - 16)], kinds())
    lb, _ = prefill("b1", B)
    check("a second conversation keeps the first one's tail",
          ("tail", 44) in kinds() and ("tail", 36) in kinds(), kinds())
    A2 = A + [5, 9, 17, 33, 2, 8, 41, 7, 19, 23]
    la2, _ = prefill("a2", A2)
    check("the first conversation's next turn hits its tail after another conversation ran",
          runner._native_req["a2"]["hit"] == 44, runner._native_req["a2"]["hit"])
    check("and equals a cold run", close(la2, cold(A2)))
    tails = [n for k, n in kinds() if k == "tail"]
    check("its new tail replaces the one it started from", sorted(tails) == [36, len(A2) - 16], kinds())
    B2 = B + [3, 4, 5, 6, 7, 8, 9, 10]
    lb2, _ = prefill("b2", B2)
    check("the second conversation still hits its own tail", runner._native_req["b2"]["hit"] == 36 and close(lb2, cold(B2)))

    # A prompt that shares only an earlier part: the deepest shared grid checkpoint.
    C = A[:40] + [(13 * i + 1) % 110 for i in range(30)]
    lc, _ = prefill("c1", C)
    check("a branching prompt starts from the deepest shared checkpoint",
          runner._native_req["c1"]["hit"] == 32, runner._native_req["c1"]["hit"])
    check("and equals a cold run", close(lc, cold(C)))
    D = [1] + A[1:]
    prefill("d1", D)
    check("a prompt sharing nothing misses", runner._native_req["d1"]["hit"] == 0)

    # Two requests restored from one entry do not disturb each other or the entry.
    fresh()
    prefill("a1", A)
    x1, cx = prefill("x", A + [50, 51, 52, 53, 54, 55, 56, 57, 58])
    for t in (5, 9, 17, 33):
        model(mx.array([[t]], dtype=mx.int32), cache=cx)
    C2 = A[:40] + [99, 98, 97, 96, 95, 94, 93, 92, 91, 90, 89, 88]
    y1, _ = prefill("y", C2)
    check("an entry serves again after a request restored from it decoded on", close(y1, cold(C2)))

    # Limits: least recently used entries go first, the newest always stays.
    fresh(max_entries=3)
    prefill("a1", A)
    check("the entry count is capped", len(runner._native_prefixes) == 3, kinds())
    check("the newest entry survives", ("tail", 44) in kinds(), kinds())
    one = runner._native_prefixes.bytes() // 3
    fresh(max_gb=(2 * one + one // 2) / 1024**3)
    prefill("a1", A)
    check("the byte budget evicts", len(runner._native_prefixes) <= 3 and runner._native_prefixes.bytes() <= 2 * one + one // 2,
          (kinds(), runner._native_prefixes.bytes(), one))
    fresh(max_gb=1e-9)
    prefill("a1", A)
    check("an entry over the budget alone is still kept", kinds() == [("tail", 44)], kinds())
    P = [9] * 20
    c = npc.NativePrefixCache(max_bytes=1 << 30, max_entries=4)
    c.insert(npc.PrefixEntry(tokens=P[:10], saved=[], draft=None, kind=npc.TAIL))
    check("an equal prompt does not hit; a longer one does", c.lookup(P[:10]) is None and c.lookup(P[:11]) is not None)
    check("the doubling grid", [p for p in range(8, 200, 8) if npc.grid_due(position=p, last=0)][:1] == [8]
          and not npc.grid_due(position=24, last=16) and npc.grid_due(position=32, last=16))

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
