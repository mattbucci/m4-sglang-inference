# inkling2, 26-instance sealed SWE-bench Lite cell on omp: 19/26 non-empty, local scorer 5/26

The qwen36 scorecard's 26 instances (`../qwen36-omp-final-26inst-2026-11-12/`) on `mlx-community/Inkling-2-Mini-4bit`
served by the `inkling2` preset: SGLang v0.5.23 with patches through 049 (native cache mode, DSpark with the intuit
draft and three drafts per verify, the native prefix cache, the no-call grammar under `tool_choice: "none"`),
omp 18.12.2, sealed harness, 1800 s per instance, context window 131072, output budget 8192. The proxy's
`enable_thinking=false` does not switch Inkling's thinking (its switch is `reasoning_effort`), so the model thought at its
default effort; omp sends no sampling fields, so decoding is sampled at the checkpoint's generation config.
`PRESET=inkling2 MODEL_KEY=inkling2 TIMEOUT=1800 INSTANCE_IDS="<the 26>" bash evals/swebench/smoke.sh`. One server served
all 26 in sequence; 0 tracebacks.

## Result

- Non-empty patches: **19/26**.
- At the 1800 s cap: 9 instances (3 still with a patch). Rollout wall: 441 min.
- `score_local.py`: **5/26** resolved (django__django-10914, django__django-10924, django__django-11001, django__django-11039, pylint-dev__pylint-5859). The scorer could not
  build the environment for 8 instances, so the count is a floor. The official number needs the Docker
  harness on the 3090: `../../exports/inkling2-omp-26inst-predictions.jsonl`.
- DSpark under sampled decoding: 581,419 tokens from 257,563 target forwards (2.26 tokens per forward), 323,856 of
  769,840 drafted tokens kept (42.1%).
- Native prefix cache: 1,149 of 1,177 chat requests reused the previous turn's cache entry; 26 of the 28 misses are
  session starts.

## Per instance

| Instance | Rollout s | Patch bytes | Local scorer |
|---|---:|---:|---|
| astropy__astropy-12907 | 398 | 504 | install_fail |
| astropy__astropy-14182 | 1805 | 1323 | install_fail |
| astropy__astropy-14365 | 531 | 989 | install_fail |
| astropy__astropy-14995 | 405 | 804 | install_fail |
| astropy__astropy-6938 | 1804 | 517 | install_fail |
| astropy__astropy-7746 | 1042 | 1534 | install_fail |
| django__django-10914 | 474 | 3512 | resolved |
| django__django-10924 | 531 | 2102 | resolved |
| django__django-11001 | 1489 | 3603 | resolved |
| django__django-11019 | 1659 | 0 | empty patch |
| django__django-11039 | 281 | 2177 | resolved |
| matplotlib__matplotlib-18869 | 669 | 3194 | install_fail |
| mwaskom__seaborn-2848 | 1805 | 0 | empty patch |
| pallets__flask-4045 | 317 | 1026 | f2p 0/2, p2p 50/50 |
| psf__requests-1963 | 495 | 503 | f2p 6/7, p2p 112/112 |
| psf__requests-2148 | 275 | 1769 | f2p 9/10, p2p 118/118 |
| pydata__xarray-3364 | 1807 | 0 | empty patch |
| pylint-dev__pylint-5859 | 245 | 650 | resolved |
| pylint-dev__pylint-6506 | 946 | 2839 | f2p 0/2, p2p 0/6 |
| pytest-dev__pytest-11143 | 275 | 896 | f2p 1/1, p2p 110/114 |
| pytest-dev__pytest-11148 | 1802 | 0 | empty patch |
| scikit-learn__scikit-learn-10297 | 176 | 1551 | install_fail |
| sphinx-doc__sphinx-10325 | 1808 | 0 | empty patch |
| sphinx-doc__sphinx-10451 | 1804 | 1132 | f2p 2/2, p2p 77/80 |
| sympy__sympy-11400 | 1814 | 0 | empty patch |
| sympy__sympy-11870 | 1805 | 0 | empty patch |

## Scored again

`rescore/` holds this run's verdicts from the current `score_local.py` (all 26 environments build; a
pass-to-pass test that fails on this host with no patch applied is not charged; a patch that breaks the
install is scored): **13/26** resolved (`astropy-12907`, `astropy-14182`, `astropy-14365`, `astropy-14995`, `astropy-6938`, `django-10914`, `django-10924`, `django-11001`, `django-11039`, `matplotlib-18869`, `pylint-5859`, `pytest-11143`, `scikit-learn-10297`).
`scores.jsonl` is the scorer as it was when the run was made: 5/26.
Not counted in the bake-off table: `matplotlib-18869`, whose session read the answer (`../../README.md`, archive audit).
