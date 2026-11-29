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
from sglang.srt.configs import Inkling2LoopMMConfig  # noqa: E402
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

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
