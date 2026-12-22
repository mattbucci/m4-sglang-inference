#!/usr/bin/env python3
"""Qwen4 requests decoded in one forward on merged native caches (patch 058's path, on in the qwen4 preset). No server, no download:
a tiny random Qwen4 in float32, in the qwen4 env (skips elsewhere).

  1. model: three prompts of different lengths, below and past the indexer's budget, join a NativeBatch and
     decode together; every step's logits equal the same request decoded alone, across a leave and a join
  2. runner: decode_batch_start / decode_batch_start_chained route a step of several requests through the
     batch; greedy tokens equal solo decoding; a request read back leaves with its own list
"""
import importlib.util
import os
import sys

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402

if importlib.util.find_spec("mlx_lm.models.qwen4_exp") is None:
    print("SKIP: this env's mlx-lm has no qwen4_exp (run in sglang-101-qwen4)")
    raise SystemExit(0)
from mlx_lm.models import qwen4_exp  # noqa: E402

from sglang.srt.hardware_backend.mlx.inkling2_batch import NativeBatch, NativeCacheMap  # noqa: E402
from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner  # noqa: E402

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
TOL = 1e-4
fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


mx.random.seed(0)
model = qwen4_exp.Model(qwen4_exp.ModelArgs.from_dict({"model_type": "qwen4_moe", "text_config": TEXT}))
model.set_dtype(mx.float32)
mx.eval(model.parameters())
PROMPTS = {"a": [(5 * i + 3) % 120 + 2 for i in range(5)], "b": [(7 * i + 1) % 120 + 2 for i in range(23)],
           "c": [(11 * i + 9) % 120 + 2 for i in range(41)], "d": [(3 * i + 4) % 120 + 2 for i in range(9)]}


def prefill(p):
    cache = model.make_cache()
    tok = int(model(mx.array([p]), cache=cache)[0, -1].argmax())
    mx.eval([c.state for c in cache])
    return cache, tok


def solo_stream(p, steps):
    cache, tok = prefill(p)
    out = [tok]
    for _ in range(steps - 1):
        out.append(int(model(mx.array([[out[-1]]]), cache=cache)[0, -1].argmax()))
    return out


print("1. model")
solo, toks, batch = {}, {}, NativeBatch()
for k in "abc":
    solo[k], toks[k] = prefill(PROMPTS[k])
    batch.join(req_id=k, cache=prefill(PROMPTS[k])[0], offset=len(PROMPTS[k]))
worst = 0.0


def step():
    global worst
    out = batch.step(model, {k: toks[k] for k in batch.req_ids})
    for k in list(out):
        ref = model(mx.array([[toks[k]]]), cache=solo[k])[0, -1]
        worst = max(worst, float(mx.abs(out[k] - ref).max()))
        toks[k] = int(ref.argmax())


for _ in range(6):
    step()
check("three rows, lengths 5 / 23 / 41 (budget 8): logits equal solo", worst < TOL, worst)
batch.leave("b")
for _ in range(3):
    step()
solo["d"], toks["d"] = prefill(PROMPTS["d"])
batch.join(req_id="d", cache=prefill(PROMPTS["d"])[0], offset=len(PROMPTS["d"]))
for _ in range(6):
    step()
check("after a leave and a later join", worst < TOL, worst)
own = batch.extract("c")
ref = model(mx.array([[toks["c"]]]), cache=solo["c"])[0, -1]
got = model(mx.array([[toks["c"]]]), cache=own)[0, -1]
check("an extracted row decodes on alone", float(mx.abs(got - ref).max()) < TOL)

print("2. runner")
r = object.__new__(MlxModelRunner)
r.model = model
r.disable_radix_cache = True
r._native_cache_only = True
r._cache_layout = r._native_cache_layout()
r._req_token_ids, r._req_sampling, r._req_caches = {}, {}, {}
r._sanitize_nan = False
r._lookup_rows = 0
r.is_vlm = False
r._attention_wrapper_batchable = False
r._req_pool_idx, r._req_synced_offset = {}, {}
os.environ["SGLANG_MLX_INKLING_BATCH"] = "1"
r._maybe_batch_native_decode()
check("batching installed", isinstance(r._req_caches, NativeCacheMap) and r._native_batch is not None)
names = {"x": "a", "y": "b", "z": "c"}
STEPS = 8
want = {n: solo_stream(PROMPTS[p], STEPS) for n, p in names.items()}
for n, p in names.items():
    cache, tok = prefill(PROMPTS[p])
    r._req_caches[n] = cache
    r._req_token_ids[n] = list(PROMPTS[p]) + [tok]


def finalize(pending):
    for rid, t in zip(pending.req_ids, [int(t) for t in pending.lazy_tokens.tolist()]):
        r._req_token_ids[rid].append(t)


pending = r.decode_batch_start(["y", "x", "z"])
check("three requests share one batch", sorted(r._native_batch.req_ids) == ["x", "y", "z"])
chained = r.decode_batch_start_chained(pending)
finalize(pending)
finalize(chained)
for _ in range(2):
    finalize(r.decode_batch_start(["x", "y", "z"]))
finalize(r.decode_batch_start(["x"]))
check("a one-request step takes that request out alone", sorted(r._native_batch.req_ids) == ["y", "z"])
finalize(r.decode_batch_start(["y", "z"]))
finalize(r.decode_batch_start(["z", "x", "y"]))
for n, p in names.items():
    got = r._req_token_ids[n][len(PROMPTS[p]):]
    check(f"{n}: greedy tokens equal solo through chaining and regrouping", got == want[n][: len(got)], (got, want[n]))
cache = r._req_caches["y"]
check("reading a batched request extracts its own list", isinstance(cache, list) and "y" not in r._native_batch)
check("the extracted list counts the request's tokens",
      int(r._first_attention_cache(cache).offset) == len(r._req_token_ids["y"]) - 1)
r.remove_request("z")
check("remove_request drops a batched row", "z" not in r._native_batch and "z" not in r._req_caches)
print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
