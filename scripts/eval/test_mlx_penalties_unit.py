#!/usr/bin/env python3
"""Unit test for repetition, frequency, presence and min_new_tokens penalties on MLX (issue #4).

Metal (small arrays), no server, no model.

  1. Rows: penalty_rows + apply_penalties reproduce SGLang's penalties (sampling/penalties.py)
     (BatchedPenalizerOrchestrator with the four penalizers, as CUDA's default
     overlap path applies them) step by step over a token stream, for a batch
     mixing every penalty and none.
  2. Order: penalties come before logit_bias / grammar rows, as on CUDA (a
     repetition-scaled logit gets its bias added after scaling).
  3. Runner: greedy selection moves off a penalized token; a request without
     penalties is untouched; removing the request drops its rows.
  4. Lookup decode stays off while a request has penalty rows without a draft spec
     (the worker adds one, patch 083; test_lookup_penalties_unit.py).
  5. Chain rule: a batch with a penalized request does not chain; min_new_tokens
     stops counting once the output reaches it.
  6. Worker: rows built from each request's output at launch, None for an
     unpenalized request.

  python scripts/eval/test_mlx_penalties_unit.py
"""
import sys
from types import SimpleNamespace

import numpy as np
import torch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402

from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner  # noqa: E402
from sglang.srt.hardware_backend.mlx.sampling import (  # noqa: E402
    GREEDY_PARAMS,
    apply_penalties,
    penalty_rows,
    request_penalized,
    request_stop_ids,
)
from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker  # noqa: E402
from sglang.srt.sampling.penalties import _compute_logit_penalties  # noqa: E402

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


def make_req(rid, *, freq=0.0, pres=0.0, rep=1.0, min_new=0, stop=(), eos=(), output=()):
    sp = SimpleNamespace(frequency_penalty=freq, presence_penalty=pres, repetition_penalty=rep,
                         min_new_tokens=min_new, stop_token_ids=set(stop))
    tok = SimpleNamespace(additional_stop_token_ids=set(), eos_token_id=None)
    return SimpleNamespace(rid=rid, sampling_params=sp, eos_token_ids=set(eos), tokenizer=tok, output_ids=list(output))


class FakeBatch:  # weakref-able, as the orchestrator holds its batch by weakref
    def __init__(self, reqs):
        self.reqs = reqs
        self.device = "cpu"


def same(a, b):
    a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
    inf_a, inf_b = np.isinf(a), np.isinf(b)
    if not np.array_equal(inf_a, inf_b) or not np.array_equal(a[inf_a], b[inf_b]):
        return False, "inf positions differ"
    err = float(np.max(np.abs(a[~inf_a] - b[~inf_b]))) if (~inf_a).any() else 0.0
    return err < 1e-5, err


print("1. rows against SGLang's penalties")
V = 48
reqs = [
    make_req("freq", freq=0.7),
    make_req("pres+rep", pres=0.4, rep=1.3),
    make_req("rep", rep=0.8),
    make_req("all+min", freq=0.2, pres=0.1, rep=1.5, min_new=3, stop=(5,), eos=(7,)),
    make_req("none"),
]
rng = np.random.default_rng(0)
stream = [[3, 9, 3, 11, 9], [9, 9, 2, 40, 2], [1, 3, 3, 3, 5], [5, 7, 5, 30, 7], [4, 4, 4, 4, 4]]


def col(values):
    return torch.tensor(values, dtype=torch.float32).unsqueeze(1)


# One stop-id row per request, padded with the vocab size (the column the reference drops).
stops = [sorted(request_stop_ids(r)) for r in reqs]
width = max(1, max(len(x) for x in stops))
stop_ids = torch.tensor([x + [V] * (width - len(x)) for x in stops], dtype=torch.long)
for step in range(6):
    logits = rng.normal(0, 3, size=(len(reqs), V)).astype(np.float32)
    # CUDA's order: the additive penalties, then the scaling ones.
    counts = torch.zeros((len(reqs), V), dtype=torch.float32)
    for i, r in enumerate(reqs):
        for t in r.output_ids:
            counts[i, t] += 1
    acc, scaling = _compute_logit_penalties(
        counts, torch.tensor([float(len(r.output_ids)) for r in reqs]),
        col([r.sampling_params.frequency_penalty for r in reqs]),
        col([r.sampling_params.presence_penalty for r in reqs]),
        col([r.sampling_params.repetition_penalty for r in reqs]),
        torch.tensor([float(r.sampling_params.min_new_tokens) for r in reqs]).unsqueeze(1), stop_ids)
    ref = torch.tensor(logits) + acc
    ref = torch.where(ref < 0, ref * scaling, ref / scaling)
    adds, scales = [], []
    for r in reqs:
        sp = r.sampling_params
        add, scale = penalty_rows(output_ids=r.output_ids, vocab_size=V, frequency=sp.frequency_penalty,
                                  presence=sp.presence_penalty, repetition=sp.repetition_penalty,
                                  min_new_tokens=sp.min_new_tokens, stop_ids=request_stop_ids(r))
        adds.append(np.zeros(V, np.float32) if add is None else add)
        scales.append(np.ones(V, np.float32) if scale is None else scale)
    got = apply_penalties(mx.array(logits), mx.array(np.stack(adds)), mx.array(np.stack(scales)))
    ok, err = same(np.array(got), ref.numpy())
    check(f"step {step}: equals SGLang's penalties (output length {step})", ok, err)
    if step < 5:
        toks = [s[step] for s in stream]
        for r, t in zip(reqs, toks):
            r.output_ids.append(t)
add, scale = penalty_rows(output_ids=[], vocab_size=V, frequency=0.5, presence=0.5, repetition=2.0,
                          min_new_tokens=0, stop_ids=[])
check("no output yet: every penalty is inert", add is None and scale is None)

print("2. order against logit_bias")
runner = object.__new__(MlxModelRunner)
runner._enable_sampling = True
runner._sanitize_nan = False
runner._req_penalties = {}
runner._req_sampling = {"a": GREEDY_PARAMS, "b": GREEDY_PARAMS}
logits = mx.array([[2.0, 1.9, 0.0, -1.0], [2.0, 1.9, 0.0, -1.0]])
scale_row = mx.array([2.0, 1.0, 1.0, 2.0])
runner.set_request_penalties({"a": (None, scale_row), "b": None})
bias = mx.array([[1.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 0.0]])
edited = runner._edited_logits(runner._penalized(logits, ["a", "b"]), bias)
check("scaled then biased: 2 / 2 + 1 and -1 * 2 + 1", np.allclose(np.array(edited[0]), [2.0, 1.9, 0.0, -1.0]),
      np.array(edited[0]).tolist())
check("a row without penalties is untouched", np.allclose(np.array(edited[1]), [2.0, 1.9, 0.0, -1.0]))

print("3. runner selection")
caches = [[None], [None]]
toks, _ = runner._select_tokens_with_logprobs(logits, ["a", "b"], caches)
check("greedy moves off the penalized token; the other row keeps its argmax", toks.tolist() == [1, 0], toks.tolist())
runner.set_request_penalties({"a": None})
toks, _ = runner._select_tokens_with_logprobs(logits, ["a", "b"], caches)
check("clearing the rows restores plain argmax", toks.tolist() == [0, 0], toks.tolist())
runner.set_request_penalties({"a": (mx.array([-5.0, 0.0, 0.0, 0.0]), None)})
runner._req_token_ids, runner._req_caches = {}, {}
runner._req_pool_idx, runner._req_synced_offset, runner._lookahead_aux_base = {}, {}, {}
runner._native_prefix_on = False
runner._lookup_rows = {}
runner.is_vlm = False
runner._attention_kv_pool = None
runner.remove_request("a")
check("remove_request drops the rows", "a" not in runner._req_penalties)
runner.set_request_penalties({"b": (None, mx.ones((4,)))})
runner.clear()
check("clear drops every request's rows", not runner._req_penalties)

print("4. lookup decode")
seen = {}


def fake_lookup(*, req_ids, plain_logits):
    seen["plain"] = plain_logits
    return SimpleNamespace(), None


runner._lookup_rows = {"a": object()}
runner._lookup_decode_start = fake_lookup
runner.set_request_penalties({"a": (None, mx.ones((4,)))})
runner.decode_batch_start(["a"])
check("penalty rows without a draft spec keep lookup decode off", seen.get("plain") is False, seen)
runner.set_request_penalties({"a": None})
runner.decode_batch_start(["a"])
check("without them it may run", seen.get("plain") is True, seen)

print("5. chain rule")
check("frequency penalty is penalized", request_penalized(make_req("x", freq=0.1)))
check("defaults are not", not request_penalized(make_req("x")))
check("min_new_tokens counts while the output is shorter",
      request_penalized(make_req("x", min_new=2, output=[1])) and not request_penalized(make_req("x", min_new=2, output=[1, 2])))
from sglang.srt.hardware_backend.mlx import scheduler_mixin  # noqa: E402

scheduler_mixin.get_device = lambda: SimpleNamespace(mlx_enable_sampling=True)
info = SimpleNamespace(facts=SimpleNamespace(custom_logit_processor=False))
chain_safe = scheduler_mixin.SchedulerMlxOverlapMixin._mlx_batch_chain_safe
check("a batch with a penalized request does not chain",
      not chain_safe(None, SimpleNamespace(sampling_info=info, has_grammar=False, reqs=[make_req("x"), make_req("y", rep=1.1)])))
check("a batch without one chains",
      chain_safe(None, SimpleNamespace(sampling_info=info, has_grammar=False, reqs=[make_req("x")])))

print("6. worker")
pushed = {}
fake_worker = SimpleNamespace(_sampling_active=lambda batch: True,
                              _mlx_runner=SimpleNamespace(set_request_penalties=pushed.update))
wbatch = SimpleNamespace(sampling_info=SimpleNamespace(vocab_size=8),
                         reqs=[make_req("p", freq=1.0, output=[2, 2, 5]), make_req("q", output=[1])])
MlxTpModelWorker._push_penalty_rows(fake_worker, wbatch)
add, scale = pushed["p"][:2]
check("rows come from the request's output", scale is None and np.array(add).tolist() == [0, 0, -2, 0, 0, -1, 0, 0],
      None if add is None else np.array(add).tolist())
check("an unpenalized request gets None", "q" in pushed and pushed["q"] is None)

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
