#!/usr/bin/env python3
"""CPU unit test for patch 068: a prompt forward whose next-token row holds NaN
is reported once, so the worker aborts the request and keeps it out of the
prefix caches (after the R9700's patch 151).

  1. The flag follows the row: a clean row reports nothing, a row with one
     NaN reports the request once.
  2. The guard off notes nothing.
  3. The inject counter reports the Nth prompt and no other.
  4. Native cache mode drops the prefix entries the broken prompt would start
     from again and keeps the others.

  python scripts/eval/test_prompt_nan_guard_unit.py   (sglang-0523 env)
"""
import sys

import mlx.core as mx

from sglang.srt.hardware_backend.mlx import model_runner as mr
from sglang.srt.hardware_backend.mlx.native_prefix_cache import (
    TAIL,
    NativePrefixCache,
    PrefixEntry,
)

FAILS = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f" ({detail})" if detail and not ok else ""))
    if not ok:
        FAILS.append(name)


def runner(guard=True, inject=0):
    r = mr.MlxModelRunner.__new__(mr.MlxModelRunner)
    r._prompt_nan_guard = guard
    r._prompt_nan_inject = inject
    r._prompt_nan_flags, r._prompt_nan_found = {}, set()
    r._req_token_ids = {}
    return r


def main():
    clean = mx.array([[0.5, -1.0, 2.0]])
    broken = mx.array([[0.5, float("nan"), 2.0]])

    print("1. the flag follows the row")
    r = runner()
    r._note_prompt_row("a", clean)
    r._settle_prompt_row("a")
    check("a clean row reports nothing", not r.take_broken_prompt("a"))
    r._note_prompt_row("b", broken)
    r._settle_prompt_row("b")
    check("a row with NaN reports the request", r.take_broken_prompt("b"))
    check("only once", not r.take_broken_prompt("b"))
    r._settle_prompt_row("never-noted")
    check("a request with no noted row reports nothing", not r.take_broken_prompt("never-noted"))

    print("2. guard off")
    r = runner(guard=False)
    r._note_prompt_row("a", broken)
    r._settle_prompt_row("a")
    check("nothing is noted", not r._prompt_nan_flags and not r.take_broken_prompt("a"))

    print("3. inject")
    r = runner(inject=2)
    for rid in ("p1", "p2", "p3"):
        r._note_prompt_row(rid, clean)
        r._settle_prompt_row(rid)
    check("the second prompt is reported, the others are not",
          [r.take_broken_prompt(x) for x in ("p1", "p2", "p3")] == [False, True, False])

    print("4. native prefix entries")
    r = runner()
    r._native_prefix_on = True
    r._native_prefixes = NativePrefixCache(max_bytes=1 << 30, max_entries=8)
    for tokens in ([1, 2, 3], [1, 2, 3, 4, 5], [9, 9, 9]):
        r._native_prefixes.insert(PrefixEntry(tokens=tokens, saved=[], draft=None, kind=TAIL))
    r._req_token_ids["n"] = [1, 2, 3, 4, 5, 6, 7]
    r._note_prompt_row("n", broken)
    r._settle_prompt_row("n")
    check("entries the prompt starts with are dropped, others kept",
          [e.tokens for e in r._native_prefixes.entries] == [[9, 9, 9]],
          [e.tokens for e in r._native_prefixes.entries])

    print(f"\n{'ALL PASS' if not FAILS else 'FAILED: ' + ', '.join(FAILS)}")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
