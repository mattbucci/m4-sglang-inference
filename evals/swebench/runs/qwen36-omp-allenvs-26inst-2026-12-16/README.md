# qwen36 with every test environment on the fixed harness, 26-instance sealed SWE-bench Lite cell on omp: 12/26 resolved, 25/26 non-empty, 96 min

The scorecard's 26 instances on the preset `qwen36` (`mlx-community/Qwen3.6-35B-A3B-4bit`):
`PRESET=qwen36 TIMEOUT=900 INSTANCE_IDS=scorecard bash evals/swebench/smoke.sh`, omp 18.12.2, thinking off,
patch series through 087. The command of `../qwen36-omp-allenvs-26inst-2026-12-15/`, a day later, on the
harness with four things that cell did not have:

- the checkout keeps the tags on the base commit's history (issue #63), so pytest and matplotlib install
  under their real version;
- a requests session gets an httpbin on loopback (issue #64);
- a checkout with no `pyproject.toml` installs as a path entry (issue #64), so pylint registers its
  checkers under `pytest`;
- the profile closes what the temp directories held before the session started (issue #65).

The first three reach six of the 26 sessions (`../qwen36-omp-hostfix-6inst-2026-12-16/` ran those six
alone). No session of the December 15 cell read anything another session had left.

## Result

| | December 15 | This cell |
|---|--:|--:|
| Non-empty patches | 26 | 25 |
| **Resolved** | 10 | **12** |
| Sessions that end on their own | 23 | 24 |
| At the 900 s cap | 3 | 1 |
| Ended on the output cap | 0 | 1 |
| Assistant turns | 1,328 | 1,237 |
| Output tokens a turn | 214 | 186 |
| Median session, s | 96 | 146 |
| Sessions that run a test runner | 26 | 25 |
| Test runs | 190 | 158 |
| `edit` calls rejected | 111 of 208 | 123 of 208 |
| Session wall, min | 101 | 83 |
| Cell wall with setup, min | 113 | 96 |

(`session_stats.py <both runs> --instances`, `compare_cells.py`; both cells scored by the current
`score_local.py`.)

**12 and 10 are two samples of one model.** Eight instances resolve in both cells, four only here
(`astropy-6938`, `django-10924`, `requests-1963`, `xarray-3364`) and two only there (`astropy-12907`,
`django-11001`): exact McNemar p = 0.69. One of the four is a harness fix at work. `requests-1963` failed
one fail-to-pass test on December 15, when a session's test run went to httpbin.org and came back with
HTTP 429; with a local httpbin the session sees its tests pass, here and in the six-instance run. The other
five moves are instances no fix reaches.

**The cell is 17 minutes shorter because fewer sessions sit at the cap.** Three did on December 15
(`pytest-11148`, `sphinx-10451`, `sympy-11870`, 900 s each); here one does (`django-11019`, 27 test runs,
2 of 16 fail-to-pass tests). The median session is longer, 146 s against 96.

## The six instances the harness fixes reach

| Instance | December 15 | The six alone | This cell |
|---|---|---|---|
| `matplotlib__matplotlib-18869` | fail-to-pass 0/4 | fail-to-pass 0/4 | fail-to-pass 0/4 |
| `psf__requests-1963` | fail-to-pass 6/7 | resolved | resolved |
| `psf__requests-2148` | resolved | resolved | resolved |
| `pylint-dev__pylint-6506` | fail-to-pass 0/2 | fail-to-pass 0/2 | fail-to-pass 0/2 |
| `pytest-dev__pytest-11143` | resolved | resolved | resolved |
| `pytest-dev__pytest-11148` | fail-to-pass 0/2, at the cap | resolved | no patch |

`pytest-11148` has three endings in three runs. Without the tags the session spent 900 s on a version
error and a `minversion` line it deleted. With them it resolved once, in 495 s, and here it reads for 19
turns, starts an answer that runs into the 8,192-token output budget mid-sentence, and ends with no edit
and no test run. That is the one session of the cell without a patch.

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/qwen36-omp-allenvs-26inst-2026-12-16`:
26 sessions under `localhost-only, no second copies, own temp directory`. Two sessions have a call in any
class and none returned content: `pytest-11148` ran `git show` on the base commit three times, and
`requests-1963` tried six times to `pip install` a test dependency and five times to look at pip's
vendored requests, which the profile closes on requests instances (pip imports it, so pip does not start
in those sessions). Four sessions left eleven entries in `/tmp` and the harness removed them. The cell
started before the profile named the system Python's bytecode cache; no session names it.

## Per instance

| Instance | End | Session s | Turns | Test runs | Patch bytes | Verdict | December 15 |
|---|:-:|--:|--:|--:|--:|---|---|
| `astropy__astropy-12907` | own | 65 | 16 | 1 | 1,322 | fail-to-pass 0/2, pass-to-pass 13/13 | resolved, own |
| `astropy__astropy-14182` | own | 319 | 69 | 5 | 1,252 | fail-to-pass 0/1, pass-to-pass 9/9 | fail-to-pass 0/1, own |
| `astropy__astropy-14365` | own | 53 | 15 | 2 | 617 | fail-to-pass 0/1, pass-to-pass 8/8 | fail-to-pass 0/1, own |
| `astropy__astropy-14995` | own | 28 | 9 | 2 | 626 | resolved | resolved, own |
| `astropy__astropy-6938` | own | 151 | 48 | 8 | 535 | resolved | fail-to-pass 0/2, own |
| `astropy__astropy-7746` | own | 189 | 66 | 2 | 1,306 | fail-to-pass 0/1, pass-to-pass 56/56 | fail-to-pass 0/1, own |
| `django__django-10914` | own | 133 | 55 | 13 | 3,648 | resolved | resolved, own |
| `django__django-10924` | own | 276 | 78 | 7 | 2,660 | resolved | fail-to-pass 0/1, own |
| `django__django-11001` | own | 231 | 75 | 5 | 913 | fail-to-pass 0/2, pass-to-pass 118/118 | resolved, own |
| `django__django-11019` | cap | 900 | 83 | 27 | 4,348 | fail-to-pass 2/16, pass-to-pass 58/58 | fail-to-pass 3/16, own |
| `django__django-11039` | own | 88 | 31 | 12 | 658 | resolved | resolved, own |
| `matplotlib__matplotlib-18869` | own | 90 | 38 | 3 | 515 | fail-to-pass 0/4, pass-to-pass 3/3 | fail-to-pass 0/4, own |
| `mwaskom__seaborn-2848` | own | 369 | 79 | 9 | 6,950 | fail-to-pass 0/1, pass-to-pass 50/50 | fail-to-pass 0/1, own |
| `pallets__flask-4045` | own | 198 | 63 | 3 | 2,644 | fail-to-pass 0/2, pass-to-pass 50/50 | fail-to-pass 0/2, own |
| `psf__requests-1963` | own | 373 | 87 | 11 | 773 | resolved | fail-to-pass 6/7, own |
| `psf__requests-2148` | own | 83 | 30 | 2 | 1,204 | resolved | resolved, own |
| `pydata__xarray-3364` | own | 240 | 58 | 8 | 1,766 | resolved | fail-to-pass 0/2, own |
| `pylint-dev__pylint-5859` | own | 88 | 28 | 4 | 676 | resolved | resolved, own |
| `pylint-dev__pylint-6506` | own | 59 | 26 | 3 | 1,194 | fail-to-pass 0/2, pass-to-pass 6/6 | fail-to-pass 0/2, own |
| `pytest-dev__pytest-11143` | own | 67 | 24 | 13 | 557 | resolved | resolved, own |
| `pytest-dev__pytest-11148` | output cap | 202 | 19 | 0 | 0 | no patch | fail-to-pass 0/2, cap |
| `scikit-learn__scikit-learn-10297` | own | 85 | 29 | 3 | 930 | resolved | resolved, own |
| `sphinx-doc__sphinx-10325` | own | 142 | 47 | 6 | 3,262 | resolved | resolved, own |
| `sphinx-doc__sphinx-10451` | own | 172 | 41 | 3 | 2,642 | fail-to-pass 0/2, pass-to-pass 80/80 | fail-to-pass 0/2, cap |
| `sympy__sympy-11400` | own | 102 | 41 | 2 | 543 | fail-to-pass 0/2, pass-to-pass 29/29 | fail-to-pass 0/2, own |
| `sympy__sympy-11870` | own | 260 | 82 | 4 | 636 | fail-to-pass 0/1, pass-to-pass 58/58 | fail-to-pass 0/1, cap |

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/` (the profile each session ran
under), `seal.txt`. The server, proxy and rollout logs and the per-instance scaffold, environment and scorer
logs stay on the rig (`*.log` is not in git).
