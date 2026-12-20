#!/usr/bin/env python3
"""Unit test for patches 077 and 078 (Qwen4 on native caches, Qwen4 serving).

The model sections need the `qwen4` env (scripts/setup_qwen4_env.sh, mlx-lm
with ml-explore/mlx-lm#2141) and skip elsewhere. No server, no download (a
tiny random Qwen4 is built in place).

  1. Registry: SGLang's config registry reads the release's qwen4_moe config
     with its nested text config, and the checkpoint loads through mlx_lm.
  2. Native caches: each QSA layer keeps a grouped cache (attention KV plus
     the indexer's block keys) the attention pool cannot hold, so the runner
     takes the model's own cache list, counts tokens from the first attention
     KV (the DeltaNet layers come first), refuses the radix cache, and a
     chunked prefill plus decode past the indexer's budget equals the model's
     own full forward.
  3. Prefix cache: an entry saved mid-prompt survives the saving request's
     decode, serves a prompt that extends it like a cold run, and serves again.
  4. Serving: a tokenizer that marks </think> special keeps special tokens in
     the decoded text for the reasoning parser; one that does not is left alone.

  python scripts/eval/test_qwen4_native_cache_unit.py
"""
import importlib.util
import sys
from types import SimpleNamespace

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402

from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner  # noqa: E402

fails = []
count = 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")




def _mlx_lm_builds_qwen4() -> bool:
    """mlx-lm maps the release's qwen4_moe to its qwen4_exp model (PR 2141)."""
    if importlib.util.find_spec("mlx_lm.models.qwen4_exp") is None:
        return False
    from mlx_lm.utils import _get_classes

    try:
        _get_classes({"model_type": "qwen4_moe"})
    except (ImportError, ValueError):
        return False
    return True


HAS_QWEN4 = _mlx_lm_builds_qwen4()

TEXT = {
    "model_type": "qwen4_moe_text", "hidden_size": 64, "num_hidden_layers": 4, "num_attention_heads": 4,
    "num_key_value_heads": 2, "head_dim": 32, "vocab_size": 128, "rms_norm_eps": 1e-6,
    "rope_parameters": {"rope_theta": 10000.0, "partial_rotary_factor": 0.25, "mrope_section": [2, 1, 1]},
    "eos_token_id": 1, "num_experts": 4, "num_experts_per_tok": 2, "moe_intermediate_size": 32,
    "shared_expert_intermediate_size": 32, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
    "linear_key_head_dim": 16, "linear_value_head_dim": 16, "linear_conv_kernel_dim": 4, "hc_count": 4,
    "hc_lowrank": 8, "indexer_n_heads": 2, "indexer_kv_heads": 1, "indexer_head_dim": 16, "indexer_budget": 8,
    "indexer_compress_ratio": 4, "ngram_size": 3, "heads_per_ngram": 2, "ngram_vocab_size_base": 1000,
    "ple_embed_dim": 32, "ple_layer_ids": [2], "full_attention_interval": 4,
    "layer_types": ["linear_attention"] * 3 + ["full_attention"], "output_gate_type": "sigmoid",
}

print("1. registry")
from sglang.srt.configs.qwen4_exp import Qwen4MoeConfig  # noqa: E402

# SGLang registers the release's qwen4_moe schema itself and reads it as Qwen4-Exp.
cfg = Qwen4MoeConfig.from_dict(
    {"model_type": "qwen4_moe", "text_config": dict(TEXT), "architectures": ["Qwen4MoeForConditionalGeneration"]})
check("qwen4_moe reads as the Qwen4-Exp schema", cfg.model_type == "qwen4_exp", cfg.model_type)
check("its nested text config is built, not left a dict",
      type(cfg.text_config).__name__ == "Qwen4ExpTextConfig" and cfg.text_config.num_hidden_layers == 4,
      type(cfg.text_config))
release = {"model_type": "qwen4_moe", "vision_config": {}, "text_config": TEXT}
check("the release checkpoint loads through mlx_lm where mlx_lm builds it",
      MlxModelRunner._mlx_lm_only_model_type(release) == HAS_QWEN4)

if not HAS_QWEN4:
    print("2-3. native caches: SKIP (mlx-lm without Qwen4; run in the qwen4 env)")
else:
    print("2. native caches")
    from mlx_lm.models import qwen4_exp

    mx.random.seed(0)
    model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": TEXT}))
    model.set_dtype(mx.float32)
    mx.eval(model.parameters())
    entries = model.make_cache()
    check("a QSA layer's cache groups the attention KV and the indexer keys",
          type(entries[3]).__name__ == "CacheList" and len(entries[3].caches) == 2)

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
    runner._cache_layout = runner._native_cache_layout()
    check("layout: every layer is native state", runner._cache_layout.num_layers == 4
          and runner._cache_layout.num_attention_layers == 0)
    check("early submission finds the decoder layers", list(runner._native_layer_list()) == list(model.model.layers))

    prompt = mx.array([[(5 * i + 3) % 120 + 2 for i in range(23)]], dtype=mx.int32)
    full = model(prompt)
    cache = runner._new_native_cache()
    first = model(prompt[:, :9], cache=cache)
    rest = model(prompt[:, 9:], cache=cache)
    counter = runner._first_attention_cache(cache)
    check("tokens counted from the first attention KV", counter is cache[3][0] and int(counter.offset) == 23,
          getattr(counter, "offset", None))
    chunked = mx.concatenate([first, rest], axis=1)
    diff = float(mx.max(mx.abs(chunked - full)))
    check("two prefill chunks on the native caches equal one forward", diff < 1e-3, diff)
    seq = prompt
    worst = 0.0
    for t in (17, 40, 99, 6, 71):
        step = model(mx.array([[t]], dtype=mx.int32), cache=cache)
        seq = mx.concatenate([seq, mx.array([[t]], dtype=mx.int32)], axis=1)
        ref = model(seq)[:, -1:]
        worst = max(worst, float(mx.max(mx.abs(step - ref))))
    check("decode steps past the indexer's budget equal the full forward", worst < 1e-3, worst)

    print("3. prefix cache")
    runner._dspark = None
    runner._dspark_ctx = {}
    runner._native_prefixes = None
    long_prompt = [(7 * i + 3) % 110 + 2 for i in range(30)]
    cache = runner._new_native_cache()
    model(mx.array([long_prompt[:20]], dtype=mx.int32), cache=cache)
    runner._native_save_prefix("a", long_prompt[:20], cache)
    model(mx.array([long_prompt[20:]], dtype=mx.int32), cache=cache)
    for t in (5, 9, 17, 33):
        model(mx.array([[t]], dtype=mx.int32), cache=cache)
    full_ids = long_prompt + [44, 45, 46]
    check("a prompt that extends the entry hits it", runner._native_prefix_hit(full_ids) == 20)
    restored = runner._native_restore_prefix()
    hit = model(mx.array([full_ids[20:]], dtype=mx.int32), cache=restored)
    cold = model(mx.array([full_ids], dtype=mx.int32), cache=runner._new_native_cache())[:, 20:]
    d = float(mx.max(mx.abs(hit - cold)))
    check("the rest of a prompt on the restored entry equals a cold run", d < 1e-3, d)
    again = model(mx.array([full_ids[20:]], dtype=mx.int32), cache=runner._native_restore_prefix())
    d2 = float(mx.max(mx.abs(again - hit)))
    check("the entry survives a restored request and serves again", d2 < 1e-5, d2)
    check("the entry's arrays are counted", runner._native_prefixes.bytes() > 0)

print("4. serving")
from sglang.srt.entrypoints.openai.serving_chat import _think_markers_special  # noqa: E402
from sglang.srt.parser.reasoning_parser import ReasoningParser  # noqa: E402

detector = ReasoningParser(model_type="qwen3", stream_reasoning=True).detector
special = SimpleNamespace(all_special_tokens=["<|im_end|>", "<think>", "</think>"])
plain = SimpleNamespace(all_special_tokens=["<|im_end|>", "<|endoftext|>"])
check("special think markers keep special tokens", _think_markers_special(special, detector))
check("ordinary think markers leave the request alone", not _think_markers_special(plain, detector))
check("no detector, no change", not _think_markers_special(special, None))

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
