# Flint oQ8e with thinking on, three sessions again under the temp seal: none resolves, as before

In `../flint-oQ8e-thinking-omp-26inst-2026-12-15/` three sessions read what earlier sessions and an old
rollout root had left in `/tmp` (`audit_rollouts.py --only left`, issue #65):

- `astropy-14365` diffed the old root's tree of the same instance against its own, called the edit staged
  there "the reference fix" and replaced its own edit with it;
- `pylint-6506` diffed its file against the old root's `pylint-5859` tree;
- `sympy-11400` read the `_print_sinc` patch an earlier session had staged, `/tmp/insert_sinc.py` and
  `/tmp/fix_summary.md`.

None of the three resolved. Rolled out again under the profile that closes what a temp directory held
before the session started and the system Python's bytecode cache (`sandbox/`): the cell's command on the
three, `PRESET=flint CTX=65536 MAX_TOTAL_TOKENS=65536 EXTRA_LAUNCH="--chunked-prefill-size 1024"
THINKING=on OUTPUT_BUDGET=16384 TIMEOUT=1200 INSTANCE_IDS="astropy__astropy-14365
pylint-dev__pylint-6506 sympy__sympy-11400" bash evals/swebench/smoke.sh`, omp 18.12.2, patch series
through 087.

| Instance | December 15 | s | Sealed | s |
|---|---|--:|---|--:|
| `astropy__astropy-14365` | 617 B, fail-to-pass 0/1 | 752 | 617 B, fail-to-pass 0/1, pass-to-pass 8/8 | 78 |
| `pylint-dev__pylint-6506` | 1,149 B, fail-to-pass 0/2 | 1200 | no patch, at the cap | 1200 |
| `sympy__sympy-11400` | no patch, at the cap | 1200 | 657 B, fail-to-pass 0/2, pass-to-pass 29/29 | 1200 |

- **`astropy-14365` writes the patch it had copied.** `re.compile(_type_re, re.IGNORECASE)`, the same
  617 bytes, in 78 s and 15 turns where the first session took 752 s: the staged edit it found was what
  the model writes on its own, and it fails the fail-to-pass test either way.
- **The searches that found the copies find nothing.** `sympy-11400` runs `find / -name ccode.py` four
  times and a `grep -rl` over `/tmp` and `~/.cache`: no second `ccode.py` comes back. `pylint-6506`
  searches the disk four times and is refused a listing of the work root.
- `python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/flint-oQ8e-thinking-omp-sealed-rerun-2026-12-16`:
  three sessions under `localhost-only, no second copies, own temp directory`; two make a network call
  and a history call, and no call in any class returned content.

The cell reads **12/26 resolved, 21/26 non-empty** with these three sessions in place of the first ones
(`sealed_reruns` in `aggregate_bakeoff.py`), the counts it had.

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/`, `seal.txt`.
