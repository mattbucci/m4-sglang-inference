# Qwopus3.8-27B-Coder-Flash, 26-instance sealed SWE-bench Lite cell on omp: 23/26 non-empty, local scorer 4/26

The qwen36 scorecard's 26 instances on `mattbucci/Qwopus3.8-27B-Coder-Flash-MLX-4bit` served by the
`qwen36-27b` preset (DSpark draft on), SGLang v0.5.23 with the patch series through 073, omp 18.12.2,
thinking off through the proxy, sealed harness, 1800 s per instance, context window 131072:
`AUX_SLOTS=24 MAX_RUNNING=1 MODEL=mattbucci/Qwopus3.8-27B-Coder-Flash-MLX-4bit PRESET=qwen36-27b MODEL_KEY=qwopus38-coder-flash TIMEOUT=1800 INSTANCE_IDS="<the 26>" bash evals/swebench/smoke.sh`.
One server served all 26 in sequence with no traceback.

The comparison cell is stock Qwen3.8-27B on the same instances and harness
(`../qwen38-27b-26inst-omp-2026-11-13/`). Two launch differences from it: this cell ran with the DSpark
draft (faster decode, same greedy tokens; the lane decodes sampled) and with 24 snapshot slots and one
running request, since patch 072's slot reservation leaves the default 64 slots a 256-token pool at the
harness's 0.5 memory fraction.

## Result

| | Stock Qwen3.8-27B | Qwopus Coder-Flash |
|---|---:|---:|
| Non-empty patches | 24/26 | 23/26 |
| Resolved, local scorer | 6/26 | 4/26 |
| At the 1800 s cap | 11 | 5 |
| Rollout wall | 476 min | 384 min |

- Resolved here: django__django-10914, django__django-10924, django__django-11039, sphinx-doc__sphinx-10325.
- Flips against stock: one for Qwopus (sphinx-10325), three for stock (django-11001, pylint-5859,
  sympy-11400); exact McNemar p = 0.63. Two same-settings qwen36 cells on these instances read 6 and 4,
  so this pair does not separate the fine-tune from sampling noise.
- Two instances ended with the agent exiting non-zero before the cap (astropy-7746 with a patch,
  seaborn-2848 without).
- The scorer could not build the environment for 7 instances, so the count is a floor. The official
  number needs the Docker harness on the 3090: `../../exports/qwopus38-coder-flash-omp-26inst-predictions.jsonl`.

## Per instance

| Instance | Rollout s | Patch bytes | Local scorer | Stock Qwen3.8 |
|---|---:|---:|---|---|
| astropy__astropy-12907 | 1805 | 0 | empty patch |  |
| astropy__astropy-14182 | 293 | 623 | install_fail |  |
| astropy__astropy-14365 | 293 | 1365 | install_fail |  |
| astropy__astropy-14995 | 831 | 801 | install_fail |  |
| astropy__astropy-6938 | 106 | 569 | install_fail |  |
| astropy__astropy-7746 | 1582 | 4911 | install_fail |  |
| django__django-10914 | 857 | 7569 | resolved | resolved |
| django__django-10924 | 279 | 1525 | resolved | resolved |
| django__django-11001 | 247 | 1646 | f2p 0/2, p2p 118/118 | resolved |
| django__django-11019 | 1582 | 2725 | f2p 3/16, p2p 56/58 |  |
| django__django-11039 | 375 | 2105 | resolved | resolved |
| matplotlib__matplotlib-18869 | 383 | 949 | install_fail |  |
| mwaskom__seaborn-2848 | 1350 | 0 | empty patch |  |
| pallets__flask-4045 | 303 | 958 | f2p 0/2, p2p 50/50 |  |
| psf__requests-1963 | 329 | 706 | f2p 6/7, p2p 112/112 |  |
| psf__requests-2148 | 1802 | 6522 | f2p 8/10, p2p 117/118 |  |
| pydata__xarray-3364 | 1806 | 6460 | f2p 2/2, p2p 107/110 |  |
| pylint-dev__pylint-5859 | 508 | 690 | f2p 1/1, p2p 9/10 | resolved |
| pylint-dev__pylint-6506 | 828 | 2202 | f2p 0/2, p2p 0/6 |  |
| pytest-dev__pytest-11143 | 517 | 1650 | f2p 1/1, p2p 109/114 |  |
| pytest-dev__pytest-11148 | 1803 | 2567 | f2p 2/2, p2p 127/129 |  |
| scikit-learn__scikit-learn-10297 | 309 | 1580 | install_fail |  |
| sphinx-doc__sphinx-10325 | 1576 | 4559 | resolved |  |
| sphinx-doc__sphinx-10451 | 1804 | 0 | empty patch |  |
| sympy__sympy-11400 | 775 | 515 | f2p 0/2, p2p 29/29 | resolved |
| sympy__sympy-11870 | 678 | 3632 | f2p 0/1, p2p 0/58 |  |

## Scored again

`rescore/` holds this run's verdicts from the current `score_local.py` (all 26 environments build; a
pass-to-pass test that fails on this host with no patch applied is not charged; a patch that breaks the
install is scored): **8/26** resolved (`astropy-14365`, `astropy-14995`, `astropy-6938`, `django-10914`, `django-10924`, `django-11039`, `scikit-learn-10297`, `sphinx-10325`).
`scores.jsonl` is the scorer as it was when the run was made: 4/26.
