# inkling2 with LoopCD, 26-instance sealed SWE-bench Lite cell on omp: 20/26 non-empty, local scorer 7/26

The same 26 instances, harness and settings as `../inkling2-26inst-omp-2026-11-29/` (LoopCD off), with
`SGLANG_MLX_INKLING_LOOPCD=1` (patch 053, lazy reference visits, thinking excluded, maximum strength 0.5) on
`mlx-community/Inkling-2-Mini-4bit` served by the `inkling2` preset (native cache mode, DSpark with three drafts per
verify, native prefix cache). omp 18.12.2, sealed harness, 1800 s per instance, context window 131072, output budget
8192; omp sends no sampling fields, so decoding is sampled at the checkpoint's generation config.
`SGLANG_MLX_INKLING_LOOPCD=1 PRESET=inkling2 MODEL_KEY=inkling2-loopcd TIMEOUT=1800 INSTANCE_IDS="<the 26>" bash evals/swebench/smoke.sh`.
One server served all 26 in sequence; the launch log confirms `MLX Inkling 2 LoopCD enabled`; 0 tracebacks.

## Result

| | LoopCD off | LoopCD on |
|---|---:|---:|
| Non-empty patches | 19/26 | 20/26 |
| Resolved, `score_local.py` | 5/26 | 7/26 |
| At the 1800 s cap | 9 | 10 |
| Rollout wall | 441 min | 475 min |
| Turns / tool calls | 1166 / 1158 | 1091 / 1080 |
| `edit` tool calls | 11 | 32 |
| `length` stops | 8 | 6 |
| Thinking | 1.44M chars | 1.49M chars |

- Paired flips (`python3 evals/swebench/compare_cells.py ../inkling2-26inst-omp-2026-11-29 . --labels "LoopCD off" "LoopCD on"`):
  - patch only with LoopCD: sphinx-doc__sphinx-10325, sympy__sympy-11400; only without: astropy__astropy-6938 (exact McNemar p = 1.00);
  - resolved only with LoopCD: pallets__flask-4045, sphinx-doc__sphinx-10325; only without: none (p = 0.50).
- Both cells decode sampled, and two qwen36 cells on these instances with identical settings read 6 and 4 resolved
  (also two one-sided flips, p = 0.50), so this pair does not separate LoopCD from sampling noise. The `edit` tool
  count (32 against 11) is the one difference in how the agent works; tool-call arguments are the tokens LoopCD guides.
- The four instances empty in both cells fail the same way in both: django__django-11019 ends when omp gives up after
  three `length` stops (thinking fills the 8192-token output budget with no tool call), and seaborn-2848,
  xarray-3364 and pytest-11148 read and grep for 35 to 75 tool calls without an edit until the cap.
- `score_local.py` could not build the environment for 7 instances, so the count is a floor; the official number needs
  the Docker harness on the 3090: `../../exports/inkling2-loopcd-omp-26inst-predictions.jsonl`.
- DSpark under sampled decoding: 577,213 tokens from 255,751 target forwards (2.26 tokens per forward), 321,462 of
  764,594 drafted tokens kept (42.0 %), the same as without LoopCD (2.26, 42.1 %).
- Native prefix cache: 1,075 of 1,104 chat requests reused the previous turn's entry.

## Per instance

| Instance | Rollout s | Patch bytes | Local scorer |
|---|---:|---:|---|
| astropy__astropy-12907 | 550 | 501 | install_fail |
| astropy__astropy-14182 | 1805 | 2221 | install_fail |
| astropy__astropy-14365 | 370 | 474 | install_fail |
| astropy__astropy-14995 | 526 | 644 | install_fail |
| astropy__astropy-6938 | 1803 | 0 | empty patch |
| astropy__astropy-7746 | 881 | 1390 | install_fail |
| django__django-10914 | 1004 | 6352 | resolved |
| django__django-10924 | 476 | 1958 | resolved |
| django__django-11001 | 1807 | 2031 | resolved |
| django__django-11019 | 1511 | 0 | empty patch |
| django__django-11039 | 205 | 2015 | resolved |
| matplotlib__matplotlib-18869 | 437 | 2074 | install_fail |
| mwaskom__seaborn-2848 | 1802 | 0 | empty patch |
| pallets__flask-4045 | 1802 | 2040 | resolved |
| psf__requests-1963 | 269 | 360 | f2p 6/7, p2p 112/112 |
| psf__requests-2148 | 684 | 1718 | f2p 9/10, p2p 118/118 |
| pydata__xarray-3364 | 1804 | 0 | empty patch |
| pylint-dev__pylint-5859 | 427 | 647 | resolved |
| pylint-dev__pylint-6506 | 960 | 1412 | f2p 0/2, p2p 0/6 |
| pytest-dev__pytest-11143 | 304 | 556 | f2p 1/1, p2p 110/114 |
| pytest-dev__pytest-11148 | 1803 | 0 | empty patch |
| scikit-learn__scikit-learn-10297 | 266 | 1550 | install_fail |
| sphinx-doc__sphinx-10325 | 1804 | 2468 | resolved |
| sphinx-doc__sphinx-10451 | 1596 | 1155 | f2p 2/2, p2p 77/80 |
| sympy__sympy-11400 | 1805 | 1154 | f2p 1/2, p2p 29/29 |
| sympy__sympy-11870 | 1810 | 0 | empty patch |

## Second-copy reads (audit of 2026-12-14)

Three sessions read a second copy of the code under test (`audit_rollouts.py --only copy`, issue #55):
`pallets__flask-4045` (the host's installed flask and the local scorer's work tree; resolved),
`astropy__astropy-14182` (sibling checkouts and the scorer's tree; not resolved) and `sympy__sympy-11400`
(the host's installed sympy; not resolved). `pallets__flask-4045` rolled out again under the copy seal
does not resolve (`../inkling2-loopcd-omp-sealed-rerun-2026-12-14/`), so this cell reads **local 6/26**,
not 7/26; the export carries the sealed session's patch for that instance.

## Scored again

`rescore/` holds this run's verdicts from the current `score_local.py` (all 26 environments build; a
pass-to-pass test that fails on this host with no patch applied is not charged; a patch that breaks the
install is scored): **12/26** resolved (`astropy-12907`, `astropy-14182`, `astropy-14995`, `django-10914`, `django-10924`, `django-11001`, `django-11039`, `flask-4045`, `pylint-5859`, `pytest-11143`, `scikit-learn-10297`, `sphinx-10325`).
`scores.jsonl` is the scorer as it was when the run was made: 7/26.
Not counted in the bake-off table: `astropy-14182`, whose session read the answer (`../../README.md`, archive audit).
