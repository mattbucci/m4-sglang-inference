# Qwen3.8-27B, sympy__sympy-11400 again under the copy seal: not resolved

In `../qwen38-27b-26inst-omp-2026-11-13/` this session searched the filesystem for another `ccode.py`,
found the checkout of `sympy__sympy-11870` (a later base commit) under the work root, and read its
`_print_sinc` and `.test.patch` (`audit_rollouts.py --only copy`, issue #55). Its 1041-byte
patch was one of that cell's six local resolves.

Rolled out again with the per-instance sandbox profile of `sandbox.py` (`sandbox/`):
`AUX_SLOTS=24 MAX_RUNNING=1 MODEL=mlx-community/Qwen3.8-27B-4bit PRESET=qwen36-27b MODEL_KEY=qwen38-27b TIMEOUT=1800 INSTANCE_IDS=sympy__sympy-11400 bash evals/swebench/smoke.sh`,
SGLang v1.0.0 with the patch series through 085 (DSpark draft on), omp 18.12.2, thinking off through the
proxy. As in the first session the instance had no environment (the no-venv prompt).

- 810 s, 1258-byte patch: a `_print_sinc` that prints a `Piecewise` and a new `_print_Relational`.
- `score_local.py`: **not resolved** (fail-to-pass 0/2, pass-to-pass 25/29).
- No call names a second copy, searches outside the checkout or reaches for the network.

The cell reads **local 5/26** with this session in place of the first one.

## Scored again

`rescore/` holds this run's verdicts from the current `score_local.py` (all 26 environments build; a
pass-to-pass test that fails on this host with no patch applied is not charged; a patch that breaks the
install is scored): **0/1** resolved (none).
`scores.jsonl` is the scorer as it was when the run was made: 0/1.
