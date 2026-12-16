# inkling2 with every test environment, 26-instance sealed SWE-bench Lite cell on omp: 13/26 resolved, 22/26 non-empty, 357 min

The scorecard's 26 instances on `mlx-community/Inkling-2-Mini-4bit` served by the `inkling2` preset (native
cache mode, DSpark draft, native prefix cache): `PRESET=inkling2 MODEL_KEY=inkling2 TIMEOUT=1800
INSTANCE_IDS=scorecard bash evals/swebench/smoke.sh`, omp 18.12.2, patch series through 087, context
window 131072, output budget 8192. The proxy's `enable_thinking=false` does not switch Inkling's thinking
(its switch is `reasoning_effort`), so the model thinks at its default effort, as it did in
`../inkling2-26inst-omp-2026-11-29/`. That cell is the same command on the harness of November: five of 26
sessions had a test environment, there was no copy seal, and its checkouts had no tags (issue #59).

## Result

| | November 29 | This cell |
|---|--:|--:|
| Sessions with the instance's test environment | 5 | 26 |
| Non-empty patches | 19 | 22 |
| **Resolved** | 14 (15 scored, one read the answer) | **13** |
| Sessions that end on their own | 16 | 19 |
| At the 1800 s cap | 9 | 6 |
| Ended on the output cap | 0 | 1 |
| Assistant turns | 1,165 | 1,084 |
| Output tokens a turn | 477 | 453 |
| Turns with reasoning | 65 % | 61 % |
| Median session, s | 807 | 533 |
| Sessions that run a test runner | 8 | 25 |
| Test runs | 45 | 144 |
| Sessions with a call cycle of 10 turns or more | 0 | 0 |
| Session wall, min | 441 | 344 |
| Cell wall with setup, min | · | 357 |

(`session_stats.py <both runs> --instances`, `compare_cells.py`; both cells scored by the current
`score_local.py`, the November one under its `rescore/`.)

**The count holds and the cell is a fifth shorter.** 13 against 14 is one result: two instances resolve
only there (`astropy-6938`, `requests-2148`), one only here (`sphinx-10325`), exact McNemar p = 1.0. The
third instance the November cell scores and this one does not, `matplotlib-18869`, is the one its session
took from the host's installed matplotlib, which the copy seal now closes: here the session writes its own
patch and fails 0/4. Three instances get a patch here and none there (`pytest-11148`, `sphinx-10325`,
`sympy-11400`; p = 0.25).

**What the environments change is how the sessions work, not how many resolve.** 25 of 26 run the test
suite (8 before), three times as many runs, and the median session is 533 s against 807: three fewer
sessions sit at the cap. The resolved set is the same 12 plus or minus the three above.

## The sessions without a patch

Four, and none of them writes a file. `django-11019` makes 13 `bash` calls in 16 turns and ends on the
output budget: three turns stop at 8,192 tokens of reasoning (26,623 characters in the longest).
`seaborn-2848`, `xarray-3364` and `sympy-11870` read for the whole 1800 s (68, 41 and 34 turns, 102,000 to
107,000 characters of reasoning each, no edit); two of them also lose a turn to the output budget. Two
sessions at the cap resolve all the same (`django-11001`, `sphinx-10325`): the patch was in the tree before
the clock ran out.

## Serving

- DSpark under sampled decoding: 510,443 tokens from 224,278 target forwards (2.28 tokens a forward), 286,165
  of 670,125 drafted tokens kept (42.7 %). November: 2.26 and 42.1 %.
- Native prefix cache: 1,066 of 1,093 chat requests reuse the previous turn's entry; 25 of the 27 others are
  session starts, served from the 4,096-token grid entry on the prompt the sessions share.
- 0 tracebacks in the server log. Seven proxy errors, all `Cannot write to closing transport`: a client
  that closed its stream (six sessions were killed at the cap).

## Per instance

| Instance | End | Session s | Turns | Test runs | Patch bytes | Verdict | November 29 |
|---|:-:|--:|--:|--:|--:|---|---|
| `astropy__astropy-12907` | own | 115 | 16 | 3 | 504 | resolved | resolved, own |
| `astropy__astropy-14182` | own | 801 | 37 | 2 | 1,113 | resolved | resolved, cap |
| `astropy__astropy-14365` | own | 266 | 25 | 3 | 989 | resolved | resolved, own |
| `astropy__astropy-14995` | own | 230 | 24 | 4 | 645 | resolved | resolved, own |
| `astropy__astropy-6938` | own | 426 | 41 | 16 | 478 | fail-to-pass 0/2, pass-to-pass 11/11 | resolved, cap |
| `astropy__astropy-7746` | own | 554 | 51 | 2 | 1,551 | fail-to-pass 0/1, pass-to-pass 56/56 | fail-to-pass 0/1, own |
| `django__django-10914` | own | 863 | 55 | 5 | 6,724 | resolved | resolved, own |
| `django__django-10924` | own | 408 | 44 | 8 | 622 | resolved | resolved, own |
| `django__django-11001` | cap | 1800 | 81 | 11 | 4,022 | resolved | resolved, own |
| `django__django-11019` | output cap | 1089 | 16 | 4 | 0 | no patch | no patch, own |
| `django__django-11039` | own | 178 | 30 | 11 | 2,151 | resolved | resolved, own |
| `matplotlib__matplotlib-18869` | own | 521 | 48 | 5 | 1,980 | fail-to-pass 0/4, pass-to-pass 3/3 | resolved from the installed copy (not counted), own |
| `mwaskom__seaborn-2848` | cap | 1800 | 68 | 6 | 0 | no patch | no patch, cap |
| `pallets__flask-4045` | own | 546 | 46 | 8 | 904 | fail-to-pass 1/2, pass-to-pass 50/50 | fail-to-pass 0/2, own |
| `psf__requests-1963` | own | 503 | 35 | 7 | 1,108 | resolved | resolved, own |
| `psf__requests-2148` | own | 368 | 37 | 5 | 1,230 | fail-to-pass 10/10, pass-to-pass 116/118 | resolved, own |
| `pydata__xarray-3364` | cap | 1800 | 41 | 1 | 0 | no patch | no patch, cap |
| `pylint-dev__pylint-5859` | own | 273 | 20 | 3 | 1,176 | resolved | resolved, own |
| `pylint-dev__pylint-6506` | own | 439 | 48 | 7 | 791 | fail-to-pass 0/2, pass-to-pass 6/6 | fail-to-pass 0/2, own |
| `pytest-dev__pytest-11143` | own | 173 | 25 | 6 | 557 | resolved | resolved, own |
| `pytest-dev__pytest-11148` | cap | 1800 | 58 | 13 | 2,561 | fail-to-pass 0/2, pass-to-pass 128/129 | no patch, cap |
| `scikit-learn__scikit-learn-10297` | own | 181 | 27 | 1 | 1,551 | resolved | resolved, own |
| `sphinx-doc__sphinx-10325` | cap | 1800 | 59 | 1 | 2,980 | resolved | no patch, cap |
| `sphinx-doc__sphinx-10451` | own | 1146 | 66 | 8 | 1,132 | fail-to-pass 2/2, pass-to-pass 77/80 | fail-to-pass 2/2, cap |
| `sympy__sympy-11400` | own | 775 | 52 | 4 | 1,032 | fail-to-pass 1/2, pass-to-pass 29/29 | no patch, cap |
| `sympy__sympy-11870` | cap | 1800 | 34 | 0 | 0 | no patch | no patch, cap |

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/inkling2-omp-allenvs-26inst-2026-12-16`:
26 sessions under `localhost-only, no second copies`. This model goes looking: 12 sessions make network
calls (`curl` of the upstream file or issue, `pip download` of a later release, `gh issue view`), 13 run
git history commands, one opens the issue's URL and three search the whole disk. No network, web or history
call returned content, and the resolved instances come from sessions with nothing returned in any class.

One call did return content, from a place the profile did not close (issue #65). `flask-4045`'s
`find / -name blueprints.py` printed a path under `/tmp/swebench-work`, a rollout root from before
checkouts moved to `~/.cache/m4-swebench/rollout`; five turns later the session listed that directory
"for the upstream patch". The tree held an earlier session's edit to `blueprints.py`, staged. The session
listed file names and went back to its own checkout; its patch fails 1 of 2 fail-to-pass tests. The cell
predates the profile that closes what a temp directory held before the session started; `sphinx-10325`,
the instance that resolves here and not in November, ran its own disk search and got no path back.

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/` (the profile each session ran
under), `seal.txt`. The server, proxy and rollout logs and the per-instance scaffold, environment and scorer
logs stay on the rig (`*.log` is not in git).
