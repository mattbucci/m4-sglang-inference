#!/usr/bin/env python3
"""Unit test for patch 083: lookup decode (drafters, n-gram lookup) on penalized requests.

Metal (small arrays), no server, no model.

  1. Rows: verify row i of a draft equals the row penalty_rows builds once the first i
     drafts are output, for frequency, presence and repetition alone and mixed, with
     drafts that repeat and drafts the output already holds.
  2. Spec: draft_penalty is None while a min_new_tokens ban is in force.
  3. Gate: lookup decode runs for no rows or rows with a spec, not for rows without one.
  4. Selection: greedy picks move off a token a kept draft just emitted; a seeded sampled
     request draws each verify row as the ordinary loop draws that position from its own
     penalized row.
  5. Worker: rows carry the spec built from the request's output.

  python scripts/eval/test_lookup_penalties_unit.py
"""
import random
import sys
from types import SimpleNamespace

import numpy as np

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import mlx.core as mx  # noqa: E402

from sglang.srt.hardware_backend.mlx.model_runner import MlxModelRunner  # noqa: E402
from sglang.srt.hardware_backend.mlx.sampling import (  # noqa: E402
    GREEDY_PARAMS,
    MlxSamplingParams,
    apply_penalties,
    draft_penalty,
    draft_penalty_rows,
    penalty_rows,
    sample_tokens,
)
from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker  # noqa: E402

fails, count = [], 0


def check(name, cond, detail=""):
    global count
    count += 1
    if not cond:
        fails.append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}{(' -- ' + str(detail)) if detail and not cond else ''}")


V = 40


def rows_of(output, freq, pres, rep):
    add, scale = penalty_rows(output_ids=output, vocab_size=V, frequency=freq, presence=pres,
                              repetition=rep, min_new_tokens=0, stop_ids=[])
    return (None if add is None else mx.array(add)), (None if scale is None else mx.array(scale))


def penalized(logits, add, scale):
    return apply_penalties(logits.astype(mx.float32), add, scale)


print("1. verify rows")
rng = random.Random(7)
cases = [(0.0, 1.5, 1.0), (0.4, 0.0, 1.0), (0.0, 0.0, 1.3), (0.3, 1.5, 1.2), (0.0, 1.5, 0.8)]
for freq, pres, rep in cases:
    worst = 0.0
    for trial in range(20):
        output = [rng.randrange(V) for _ in range(rng.randrange(0, 12))]
        # Drafts mixing repeats, tokens the output holds and fresh ones.
        pool = output[:3] + [rng.randrange(V) for _ in range(3)]
        drafts = [rng.choice(pool) if pool else rng.randrange(V) for _ in range(rng.randrange(1, 5))]
        n = len(drafts) + 1
        logits = mx.array(np.random.default_rng(trial).normal(size=(n, V)).astype(np.float32) * 3)
        add, scale = rows_of(output, freq, pres, rep)
        spec = draft_penalty(output_ids=output, frequency=freq, presence=pres, repetition=rep, min_new_tokens=0)
        adds, scales = draft_penalty_rows(add=add, scale=scale, spec=spec, drafts=drafts, rows=n, vocab_size=V)
        got = penalized(logits, adds, scales)
        for i in range(n):
            ra, rs = rows_of(output + drafts[:i], freq, pres, rep)
            want = penalized(logits[i : i + 1], ra, rs)
            worst = max(worst, float(mx.abs(got[i : i + 1] - want).max()))
    check(f"frequency {freq}, presence {pres}, repetition {rep}: row i = rows after i drafts", worst == 0.0, worst)

print("2. spec")
check("min_new_tokens ban in force: no spec",
      draft_penalty(output_ids=[1, 2], frequency=0, presence=1.5, repetition=1, min_new_tokens=5) is None)
spec = draft_penalty(output_ids=[1, 2, 2], frequency=0, presence=1.5, repetition=1, min_new_tokens=3)
check("ban lifted: spec with the output's tokens", spec is not None and dict(spec.counts) == {1: 1, 2: 2})

print("3. gate")
runner = object.__new__(MlxModelRunner)
runner._enable_sampling = True
runner._sanitize_nan = False
runner._req_penalties = {}
check("no rows: lookup runs", runner._lookup_penalty_ok("a"))
runner.set_request_penalties({"a": (None, mx.ones((V,)))})
check("rows without a spec: lookup stays off", not runner._lookup_penalty_ok("a"))
runner.set_request_penalties({"a": (None, mx.ones((V,)), None)})
check("rows with a ban (spec None): lookup stays off", not runner._lookup_penalty_ok("a"))
runner.set_request_penalties({"a": (None, mx.ones((V,)), spec)})
check("rows with a spec: lookup runs", runner._lookup_penalty_ok("a"))
seen = {}


def fake_lookup(*, req_ids, plain_logits):
    seen["plain"] = plain_logits
    return SimpleNamespace(), None


runner._lookup_rows = 4
runner._lookup_decode_start = fake_lookup
runner.decode_batch_start(["a"])
check("decode_batch_start hands a penalized request with a spec to lookup", seen.get("plain") is True, seen)
runner.set_request_penalties({"a": (None, mx.ones((V,)), None)})
runner.decode_batch_start(["a"])
check("and not one with a ban in force", seen.get("plain") is False, seen)

print("4. selection")
runner._req_sampling = {"g": GREEDY_PARAMS}
logits = mx.zeros((3, V))
logits = logits.at[:, 5].add(2.0).at[:, 6].add(1.0)
spec5 = draft_penalty(output_ids=[9], frequency=0.0, presence=1.5, repetition=1.0, min_new_tokens=0)
add, scale = rows_of([9], 0.0, 1.5, 1.0)
runner.set_request_penalties({"g": (add, scale, spec5)})
picks = runner._lookup_select(req_id="g", rows=logits, position=10, drafts=[5, 6]).tolist()
check("greedy: row 0 picks 5, row 1 (after draft 5) 6, row 2 (after 5, 6) 5 again at -1.5 vs -0.5",
      picks == [5, 6, 5], picks)
seeded = MlxSamplingParams(temperature=0.8, top_k=20, top_p=0.9, min_p=0.0, seed=1234)
runner._req_sampling = {"s": seeded}
output = [3, 4, 4, 7]
add, scale = rows_of(output, 0.2, 1.5, 1.1)
runner.set_request_penalties({"s": (add, scale, draft_penalty(
    output_ids=output, frequency=0.2, presence=1.5, repetition=1.1, min_new_tokens=0))})
drafts = [4, 8, 8]
logits = mx.array(np.random.default_rng(3).normal(size=(4, V)).astype(np.float32))
runner._rng_key = mx.random.key(0)
got = runner._lookup_select(req_id="s", rows=logits, position=50, drafts=drafts).tolist()
want = []
for i in range(4):
    ra, rs = rows_of(output + drafts[:i], 0.2, 1.5, 1.1)
    want.append(int(sample_tokens(last_logits=penalized(logits[i : i + 1], ra, rs), params=[seeded],
                                  positions=[50 + i], key=mx.random.key(99)).item()))
check("seeded sampling: verify row i = the ordinary loop's draw at position 50 + i", got == want, (got, want))

print("5. worker")
pushed = {}
fake_worker = SimpleNamespace(_sampling_active=lambda batch: True,
                              _mlx_runner=SimpleNamespace(set_request_penalties=pushed.update))
sp = SimpleNamespace(frequency_penalty=0.0, presence_penalty=1.5, repetition_penalty=1.0,
                     min_new_tokens=0, stop_token_ids=set())
tok = SimpleNamespace(additional_stop_token_ids=set(), eos_token_id=None)
req = SimpleNamespace(rid="p", sampling_params=sp, output_ids=[2, 2, 5], eos_token_ids=set(), tokenizer=tok)
MlxTpModelWorker._push_penalty_rows(fake_worker, SimpleNamespace(sampling_info=SimpleNamespace(vocab_size=8),
                                                                 reqs=[req]))
add, scale, spec = pushed["p"]
check("rows carry the spec from the output", scale is None and spec is not None
      and spec.presence == 1.5 and dict(spec.counts) == {2: 2, 5: 1}, spec)

print(f"\n{count - len(fails)}/{count} passed")
sys.exit(1 if fails else 0)
