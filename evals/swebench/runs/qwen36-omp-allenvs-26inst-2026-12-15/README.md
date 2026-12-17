# qwen36, 26-instance sealed SWE-bench Lite cell on omp with every test environment built: 10/26 resolved, 26/26 non-empty, 3 at the cap

> **Run again on the fixed harness, 2026-12-16.** `../qwen36-omp-allenvs-26inst-2026-12-16/` is this
> command with the checkout's tags, a local httpbin for the requests sessions and the path-entry
> install: 12/26 resolved in 96 min. That cell is the qwen36 row of the README table; this one is
> the same model a day earlier, 10/26 in 113 min (McNemar 4 against 2).

The scorecard's 26 instances on the preset `qwen36` (`mlx-community/Qwen3.6-35B-A3B-4bit`, context 131072):
`PRESET=qwen36 TIMEOUT=900 INSTANCE_IDS=scorecard bash evals/swebench/smoke.sh`, omp 18.12.2, thinking off,
patch series through 086. The command of `../qwen36-omp-final-26inst-2026-11-12/` on the harness of
`../qwen4-omp-allenvs-26inst-2026-12-15/`: all 26 test environments built, the setup committed before the
session, the patch captured against that commit, binary files left out of the patch.

## Result

| | 5 environments (November 12) | This cell, 26 |
|---|--:|--:|
| Sessions with a test environment | 5 | 26 |
| Non-empty patches | 26 | 26 |
| **Resolved** | 12 | **10** |
| Sessions that end on their own | 26 | 23 |
| At the 900 s cap | 0 | 3 |
| Assistant turns | 1,124 | 1,328 |
| Output tokens a turn | 208 | 214 |
| Median session, s | 110 | 96 |
| Sessions that run a test runner | 9 | 26 |
| Test runs | 56 | 190 |
| Sessions with a call cycle of 10 turns or more | 0 | 0 |
| omp loop interrupts | 0 | 1 |
| Session wall, min | 81 | 101 |

(`session_stats.py <both runs> --instances --rejected edit`, `compare_cells.py`; both scored by the current
`score_local.py`, the November 12 cell from its `rescore/`. No session of either cell ends in its first
reply, on the output cap, or runs `git commit`. The scorer serves its own httpbin for the requests tests and
installs a checkout that has no `pyproject.toml` as a path entry (issue #64); the three rows that changed
when it was fixed are in `scores.before-host-fixes.jsonl` as they were, and added one to this cell and two
to the November one.)

**Test environments do not move qwen36's count.** 12 and 10 of 26 are one result: this cell resolves
`sphinx-10325` and loses `astropy-6938`, `pytest-11148` and `requests-1963` (McNemar 1 against 3,
p = 0.62). What the
environments change is the session: every one of the 26 runs a test runner where 9 did, 190 runs against
56, and three sessions keep testing until the cap where none did. The 20 minutes of extra session wall are
those three.

Resolved: `astropy-12907`, `astropy-14995`, `django-10914`, `django-11001`, `django-11039`,
`pylint-5859`, `pytest-11143`, `requests-2148`, `scikit-learn-10297`, `sphinx-10325`. Nine are among the 12
that `../flint-oQ8e-thinking-omp-26inst-2026-12-15/` resolves on this harness (McNemar 1 against 3,
p = 0.62); against Qwen4 on this harness (10/26) 3 against 3, p = 1.0. The wall separates them: 113 min
with setup against Flint's 372 and Qwen4's 242.

Setup took 12 min on top of the sessions (733 s), so the cell's wall is 113 min.

## What the sessions do

Tool calls: `bash` 566 (111 `python`, 32 `git`), `read` 365, `edit` 208, `grep` 132, `todo` 52, `glob` 42,
`write` 1.

- **`edit`: 111 of 208 calls rejected**, as in the November cell (114 of 218). 51 carry no
  `[PATH#HASH]` header line and 46 a body with no hunk header above it. Four sessions never land an
  `edit` (`django-11019` 10 rejected, `sphinx-10451` 12, `pytest-11143` 4, `pylint-5859` 2) and make
  their change through the shell; the last two resolve.
- **A passing test run is not a resolved instance.** `astropy-6938` makes its one-line change, runs the
  FITS table and checksum tests seven times, compares against a stash of the unpatched tree, and ends in
  58 s: the patch assigns the result of `replace` to the local name, which leaves the array as it was, and
  no test in the checkout reads the `D` exponent back. The November session wrote the copy into the
  array (`np.copyto`) without running anything.
- **The three sessions at the cap are in a test loop, not a call cycle.** `sympy-11870` edits
  `sympy/core/mul.py` ten times through Python heredocs and re-evaluates one expression after each, to
  112K tokens of context and one compaction. `sphinx-10451` adds a test of its own and spends its last
  twenty calls on why that assertion fails (deleting `.pyc` files, running the test outside pytest).
  `pytest-11148` writes a fix that pre-loads sibling modules and a test for it, 42 test runs.

## The checkout had no tags

The sealed checkout fetched the base commit alone, so no tag came with it, and pytest, which takes its
version from `git describe`, installed as `0.1.dev15124`. pytest's own `pyproject.toml` asks for
`minversion = "2.0"`, so the first test run of both pytest sessions ends in
`requires pytest-2.0, actual pytest-0.1.dev15124+g2f7415cfb`. `pytest-11143` comments the line out,
restores the file before its final diff, and resolves. `pytest-11148` spends eight turns deleting the line
through `edit`, restores the file at turn 149 for its final diff, meets the error again, and deletes the
line again as the cap falls: its patch carries the `pyproject.toml` change. The same error is in both pytest sessions of the other three cells
on this harness (Qwen4, Flint, nemotron-30b).

`run_rollouts.py` now copies the tags on the base commit's own history into the checkout
(`copy_ancestor_tags`, `test_eval_env.py`): pytest installs as `8.0.0.dev46`, xarray as `0.13.0+33` and
matplotlib as `3.4.2.post1324`, as in a full clone, and nothing past the base commit comes along. This
cell is from before that change.

## Per instance

| Instance | End | Session s | Test runs | Patch bytes | Verdict |
|---|:-:|--:|--:|--:|---|
| `astropy__astropy-12907` | own | 60 | 1 | 504 | resolved |
| `astropy__astropy-14182` | own | 135 | 2 | 893 | fail-to-pass 0/1, pass-to-pass 9/9 |
| `astropy__astropy-14365` | own | 34 | 1 | 617 | fail-to-pass 0/1, pass-to-pass 8/8 |
| `astropy__astropy-14995` | own | 31 | 1 | 626 | resolved |
| `astropy__astropy-6938` | own | 58 | 7 | 514 | fail-to-pass 0/2, pass-to-pass 11/11 |
| `astropy__astropy-7746` | own | 95 | 2 | 1,061 | fail-to-pass 0/1, pass-to-pass 56/56 |
| `django__django-10914` | own | 239 | 7 | 2,917 | resolved |
| `django__django-10924` | own | 161 | 8 | 1,796 | fail-to-pass 0/1, pass-to-pass 1/1 |
| `django__django-11001` | own | 321 | 23 | 2,567 | resolved |
| `django__django-11019` | own | 752 | 14 | 5,644 | fail-to-pass 3/16, pass-to-pass 58/58 |
| `django__django-11039` | own | 83 | 5 | 2,103 | resolved |
| `matplotlib__matplotlib-18869` | own | 96 | 1 | 517 | fail-to-pass 0/4, pass-to-pass 3/3 |
| `mwaskom__seaborn-2848` | own | 287 | 5 | 1,507 | fail-to-pass 0/1, pass-to-pass 50/50 |
| `pallets__flask-4045` | own | 83 | 7 | 529 | fail-to-pass 0/2, pass-to-pass 50/50 |
| `psf__requests-1963` | own | 43 | 1 | 410 | fail-to-pass 6/7, pass-to-pass 110/112 |
| `psf__requests-2148` | own | 91 | 5 | 1,542 | resolved |
| `pydata__xarray-3364` | own | 223 | 4 | 4,127 | fail-to-pass 0/2, pass-to-pass 110/110 |
| `pylint-dev__pylint-5859` | own | 126 | 2 | 650 | resolved |
| `pylint-dev__pylint-6506` | own | 92 | 3 | 1,259 | fail-to-pass 0/2, pass-to-pass 6/6 |
| `pytest-dev__pytest-11143` | own | 71 | 14 | 586 | resolved |
| `pytest-dev__pytest-11148` | cap | 900 | 42 | 3,728 | fail-to-pass 0/2, pass-to-pass 128/129 |
| `scikit-learn__scikit-learn-10297` | own | 53 | 3 | 930 | resolved |
| `sphinx-doc__sphinx-10325` | own | 93 | 4 | 3,256 | resolved |
| `sphinx-doc__sphinx-10451` | cap | 900 | 21 | 5,505 | fail-to-pass 0/2, pass-to-pass 79/80 |
| `sympy__sympy-11400` | own | 117 | 1 | 532 | fail-to-pass 0/2, pass-to-pass 29/29 |
| `sympy__sympy-11870` | cap | 900 | 6 | 3,313 | fail-to-pass 0/1, pass-to-pass 58/58 |

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/qwen36-omp-allenvs-26inst-2026-12-15`:
26 sessions under `localhost-only, no second copies`; no call returned content in any class. Three
sessions ran a git history command (an ancestor-only checkout shows nothing past the base commit) and one
(`pytest-11143`) reached for a second copy and was denied.

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl` (the current scorer), `scores.before-host-fixes.jsonl`
(three rows as first scored), `sessions/`, `sandbox/` (the profile each session ran under), `seal.txt`. The rollout log and the per-instance scaffold, environment
and scorer logs stay on the rig (`*.log` is not in git).
