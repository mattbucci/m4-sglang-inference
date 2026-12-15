# nemotron-30b on omp with the intent field last: 16/26 non-empty, local scorer 1/26

The 26 instances of `../nemotron-30b-26inst-omp-2026-11-13/` on the same checkpoint, SGLang v1.0.0 with the
patch series through 085, omp 18.12.2, thinking off through the proxy, sealed harness, 900 s per instance:
`PRESET=nemotron-30b MODEL_KEY=nemotron-30b TIMEOUT=900 INTENT_LAST=1 INSTANCE_IDS="<the 26>" bash evals/swebench/smoke.sh`.
`INTENT_LAST=1` has the proxy move omp's `i` (intent) key last in every tool schema. One server served all 26.

## Result

- Non-empty patches: **16/26** (10/26 without the reorder). At the 900 s cap: 3. Rollout wall: 123 min.
- `score_local.py`: **1/26** resolved (django__django-11039); the earlier cell's one was pylint-dev__pylint-5859.
- Export for Docker scoring: `../../exports/nemotron-30b-intent-last-omp-26inst-predictions.jsonl`.

## Tool calls, against the earlier cell

| | Without the reorder | Intent last |
|---|---:|---:|
| bash calls / errors | 1,821 / 775 | 2,008 / 179 |
| bash calls with no `command` (the command sat in `i`) | 666 | 0 |
| calls to tools omp does not have (`str_replace_editor`, `submit`, `execute`, `finish`, unnamed) | 449 | 461 |
| `edit` / `write` calls that succeeded | 18 of 70 | 1 of 21 |

The reorder fixes the argument mix-up. What remains is the model's own tool vocabulary: a fifth of its
calls name tools from another scaffold, and its patches come from shell edits.

## Per instance

| Instance | Rollout s | Patch bytes | Local scorer |
|---|---:|---:|---|
| astropy__astropy-12907 | 275 | 1009 | patch did not apply |
| astropy__astropy-14182 | 145 | 0 | empty patch |
| astropy__astropy-14365 | 19 | 0 | empty patch |
| astropy__astropy-14995 | 86 | 627 | patch did not apply |
| astropy__astropy-6938 | 6 | 0 | empty patch |
| astropy__astropy-7746 | 6 | 0 | empty patch |
| django__django-10914 | 908 | 0 | empty patch |
| django__django-10924 | 183 | 0 | empty patch |
| django__django-11001 | 248 | 77179 | patch did not apply |
| django__django-11019 | 200 | 38642 | not resolved |
| django__django-11039 | 907 | 2722 | resolved |
| matplotlib__matplotlib-18869 | 396 | 646 | patch did not apply |
| mwaskom__seaborn-2848 | 125 | 0 | empty patch |
| pallets__flask-4045 | 211 | 23578 | not resolved |
| psf__requests-1963 | 232 | 719 | not resolved |
| psf__requests-2148 | 182 | 1168 | not resolved |
| pydata__xarray-3364 | 439 | 25126 | not resolved |
| pylint-dev__pylint-5859 | 108 | 0 | empty patch |
| pylint-dev__pylint-6506 | 211 | 4418 | not resolved |
| pytest-dev__pytest-11143 | 138 | 2053 | not resolved |
| pytest-dev__pytest-11148 | 903 | 89 | not resolved |
| scikit-learn__scikit-learn-10297 | 94 | 1538 | patch did not apply |
| sphinx-doc__sphinx-10325 | 183 | 0 | empty patch |
| sphinx-doc__sphinx-10451 | 388 | 8950 | not resolved |
| sympy__sympy-11400 | 370 | 15494 | not resolved |
| sympy__sympy-11870 | 412 | 0 | empty patch |

## Scored again

`rescore/` holds this run's verdicts from the current `score_local.py` (all 26 environments build; a
pass-to-pass test that fails on this host with no patch applied is not charged; a patch that breaks the
install is scored): **3/26** resolved (`django-11039`, `pytest-11143`, `scikit-learn-10297`).
`scores.jsonl` is the scorer as it was when the run was made: 1/26.
