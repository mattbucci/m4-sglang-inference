# inkling2 with LoopCD-Hidden, 26-instance sealed SWE-bench Lite cell on omp: 20/26 non-empty, local scorer 6/26

The same 26 instances, harness and settings as `../inkling2-26inst-omp-2026-11-29/` (LoopCD off) and
`../inkling2-loopcd-26inst-omp-2026-11-29/` (logit mode), with `SGLANG_MLX_INKLING_LOOPCD=1
SGLANG_MLX_INKLING_LOOPCD_MODE=hidden` (patch 074: contrast ahead of the coda, fixed strength 0.25, thinking rows
excluded, no reference visits) on `mlx-community/Inkling-2-Mini-4bit` served by the `inkling2` preset (native cache
mode, DSpark with three drafts per verify, native prefix cache). omp 18.12.2, sealed harness, 1800 s per instance,
context window 131072, output budget 8192; omp sends no sampling fields, so decoding is sampled at the checkpoint's
generation config.
`SGLANG_MLX_INKLING_LOOPCD=1 SGLANG_MLX_INKLING_LOOPCD_MODE=hidden PRESET=inkling2 MODEL_KEY=inkling2-loopcd-hidden TIMEOUT=1800 INSTANCE_IDS="<the 26>" bash evals/swebench/smoke.sh`.
The launch log confirms `MLX Inkling 2 LoopCD enabled: hidden mode, fixed strength 0.25, thinking excluded, no
reference visits`; 0 tracebacks.

Two instances ran on a second server boot. In the first pass pytest-dev__pytest-11143 and pytest-dev__pytest-11148
never reached the model: `uv pip install` of the venv bootstrap timed out after 120 s and the harness recorded an empty
row for each. Both were rerun with the same command on a fresh server (their rows, sessions and logs replace the
crashed ones), and `run_rollouts.py` now treats an install timeout like any other install failure (no-venv prompt).

## Result

| | LoopCD off | Logit 0.5 | Hidden 0.25 |
|---|---:|---:|---:|
| Non-empty patches | 19/26 | 20/26 | 20/26 |
| Resolved, `score_local.py` | 5/26 | 7/26 | 6/26 |
| At the 1800 s cap | 9 | 10 | 9 |
| Rollout wall | 441 min | 475 min | 479 min |
| Turns / tool calls | 1165 / 1158 | 1090 / 1080 | 1196 / 1192 |
| `edit` tool calls | 11 | 32 | 9 |
| `length` stops | 7 | 5 | 2 |
| Thinking | 1.41M chars | 1.46M chars | 1.45M chars |
| DSpark tokens per target forward | 2.26 | 2.26 | 2.28 |
| DSpark drafted tokens kept | 42.1 % | 42.0 % | 42.8 % |

All three columns are counted by one script over each run's session files, driver log and launch log, so the off and
logit columns differ by a turn or a stop from the figures in those cells' own READMEs.

- Paired flips against LoopCD off (`python3 evals/swebench/compare_cells.py ../inkling2-26inst-omp-2026-11-29 .`):
  - patch only with hidden mode: sphinx-doc__sphinx-10325, sympy__sympy-11400; only without: pallets__flask-4045
    (exact McNemar p = 1.00);
  - resolved only with hidden mode: sphinx-doc__sphinx-10325; only without: none (p = 1.00).
- Paired flips against logit mode: patch only with hidden: astropy__astropy-6938; only with logit:
  pallets__flask-4045 (p = 1.00); resolved only with logit: pallets__flask-4045; only with hidden: none (p = 1.00).
- The three cells read 5, 6 and 7 resolved with at most two discordant instances per pair. Two qwen36 cells on these
  instances with identical settings read 6 and 4, so neither LoopCD mode separates from sampling noise at 26 instances.
- The logit cell's `edit` count (32) does not recur in hidden mode (9, against 11 with LoopCD off).
- Hidden mode ends 2 turns on a `length` stop (thinking fills the 8192-token output budget) against 7 and 5; with one
  cell per arm this is an observation, not a measured effect.
- Five instances are empty in all three cells: django__django-11019, mwaskom__seaborn-2848, pydata__xarray-3364,
  pytest-dev__pytest-11148 and sympy__sympy-11870.
- `score_local.py` could not build the environment for 8 instances (astropy x6, matplotlib, scikit-learn), so the
  count is a floor; the official number needs the Docker harness on the 3090:
  `../../exports/inkling2-loopcd-hidden-omp-26inst-predictions.jsonl`.

## Per instance

| Instance | Rollout s | Patch bytes | Local scorer |
|---|---:|---:|---|
| astropy__astropy-12907 | 1454 | 504 | install_fail |
| astropy__astropy-14182 | 1805 | 806 | install_fail |
| astropy__astropy-14365 | 286 | 989 | install_fail |
| astropy__astropy-14995 | 409 | 645 | install_fail |
| astropy__astropy-6938 | 648 | 491 | install_fail |
| astropy__astropy-7746 | 1550 | 1536 | install_fail |
| django__django-10914 | 433 | 3060 | resolved |
| django__django-10924 | 897 | 1906 | resolved |
| django__django-11001 | 1586 | 2978 | resolved |
| django__django-11019 | 1807 | 0 | empty patch |
| django__django-11039 | 163 | 2185 | resolved |
| matplotlib__matplotlib-18869 | 617 | 3289 | install_fail |
| mwaskom__seaborn-2848 | 1802 | 0 | empty patch |
| pallets__flask-4045 | 1802 | 0 | empty patch |
| psf__requests-1963 | 265 | 363 | f2p 6/7, p2p 112/112 |
| psf__requests-2148 | 559 | 1226 | f2p 9/10, p2p 118/118 |
| pydata__xarray-3364 | 1804 | 0 | empty patch |
| pylint-dev__pylint-5859 | 190 | 650 | resolved |
| pylint-dev__pylint-6506 | 653 | 3769 | f2p 0/2, p2p 0/6 |
| pytest-dev__pytest-11143 | 1050 | 1017 | f2p 1/1, p2p 110/114 |
| pytest-dev__pytest-11148 | 1803 | 0 | empty patch |
| scikit-learn__scikit-learn-10297 | 151 | 1551 | install_fail |
| sphinx-doc__sphinx-10325 | 2020 | 5649 | resolved |
| sphinx-doc__sphinx-10451 | 1378 | 1101 | f2p 2/2, p2p 77/80 |
| sympy__sympy-11400 | 1808 | 984 | f2p 0/2, p2p 29/29 |
| sympy__sympy-11870 | 1806 | 0 | empty patch |

## Scored again

`rescore/` holds this run's verdicts from the current `score_local.py` (all 26 environments build; a
pass-to-pass test that fails on this host with no patch applied is not charged; a patch that breaks the
install is scored): **14/26** resolved (`astropy-12907`, `astropy-14182`, `astropy-14365`, `astropy-14995`, `astropy-6938`, `django-10914`, `django-10924`, `django-11001`, `django-11039`, `matplotlib-18869`, `pylint-5859`, `pytest-11143`, `scikit-learn-10297`, `sphinx-10325`).
`scores.jsonl` is the scorer as it was when the run was made: 6/26.
Not counted in the bake-off table: `astropy-6938`, `matplotlib-18869`, whose session read the answer (`../../README.md`, archive audit).
