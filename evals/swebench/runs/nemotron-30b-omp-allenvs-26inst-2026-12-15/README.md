# nemotron-30b, 26-instance sealed SWE-bench Lite cell on omp with every test environment built: 3/26 resolved, 18/26 non-empty, 7 sessions end in their first reply

> **Rescored 2026-12-16.** Three instances were scored again after two host defects in the local scorer
> were fixed (issue #64): httpbin.org answered the requests test suite with HTTP 429, and the editable
> install kept pylint from registering its checkers, so the dataset's own patch failed all three.
> `scores.jsonl` holds the new rows, `scores.before-host-fixes.jsonl` the old ones. The cell resolves
> **3/26** (2 before). The counts, comparisons and per-instance verdicts below are from before
> the rescoring.
>
> | Instance | Before | Now |
> |---|---|---|
> | `psf__requests-1963` | fail-to-pass 6/7, pass-to-pass 110/112 | resolved |
> | `pylint-dev__pylint-6506` | fail-to-pass 0/2, pass-to-pass 0/6 | fail-to-pass 0/2, pass-to-pass 6/6 |

The scorecard's 26 instances on the preset `nemotron-30b`: `PRESET=nemotron-30b MODEL_KEY=nemotron-30b
TIMEOUT=900 INSTANCE_IDS=scorecard bash evals/swebench/smoke.sh`, omp 18.12.2, thinking off, the intent
field moved last by the proxy (the preset's default), patch series through 086. The command of
`../nemotron-30b-intent-last-omp-26inst-2026-12-06/` on the harness of
`../qwen4-omp-allenvs-26inst-2026-12-15/`: all 26 test environments built, the setup committed before the
session, the patch captured against that commit (issue #57), binary files left out of the patch.

## Result

| | 5 environments (December 6) | This cell, 26 |
|---|--:|--:|
| Sessions with a test environment | 5 | 26 |
| Non-empty patches | 16 | 18 |
| **Resolved** | 3 | **2** |
| Sessions that end on their own | 22 | 22 |
| At the 900 s cap | 3 | 2 |
| Ended on the output cap | 1 | 2 |
| Sessions that end in their first reply | 3 | 7 |
| Assistant turns | 2,648 | 2,531 |
| Output tokens a turn | 144 | 146 |
| Median session, s | 205 | 199 |
| Sessions that run a test runner | 8 | 10 |
| Test runs | 39 | 74 |
| Sessions with a call cycle of 10 turns or more | 1 | 3 |
| Turns in those cycles | 15 | 756 |
| omp loop interrupts | 19 | 748 |
| Sessions that run `git commit` | 4 | 0 |
| Session wall, min | 123 | 107 |

(`session_stats.py <both runs> --instances`, which also prints the calls to tools omp does not have, the
rejected calls per tool and the first-reply, output-cap and `git commit` counts; `compare_cells.py`. Both
cells are scored by the current `score_local.py`, the December 6 cell from its `rescore/`.)

**Test environments and the patch capture do not move nemotron-30b's count.** 3 and 2 of 26 are one
result: this cell resolves `astropy-14995` and loses `django-11039` and `scikit-learn-10297` (McNemar 1
against 2, p = 1.0); 6 instances gain a patch and 4 lose one (p = 0.75). Resolved: `astropy-14995`,
`pytest-11143`.

The four December 6 sessions that committed their work (`django-10914`, `django-11019`, `django-11039`,
`pytest-11148`) do not commit here, and none of the four resolves: no session in this cell runs
`git commit`, `git add` or `git push`. The capture against the starting commit is covered by
`test_eval_env.py`, not by a session of this cell.

Setup took 12 min on top of the sessions (729 s), so the cell's wall is 119 min.

## The model's tool vocabulary

Tool calls: `bash` 1,349, `submit` 820, `str_replace_editor` 237, `read` 27, `finish` 22, `write` 16, `end`
10, `edit` 5, `stop` 5, unnamed 11, three others. **1,097 of 2,505 calls name a tool omp does not have**
(347 of 1,594 with `sphinx-10325` left out); omp answers each "Tool … not found". The 11 unnamed calls
fail too.

- **`str_replace_editor`, 237 calls in 19 sessions, none carried out.** 32 are `str_replace` and 26
  `create`: edits that never reach the file. `django-11039` makes its fix that way twice, reads the
  unchanged lines back, and ends by clearing its scratch scripts with `rm -f *.py` at the repository root,
  which deletes `setup.py`: that deletion is its whole patch, and the scorer records an install it breaks.
- **`submit`, `finish`, `end`, `stop`, `final`: 858 calls in 14 sessions.** `sphinx-10325` calls `submit`
  with no arguments 734 times, omp's loop guard interrupting 730 of them, until the 900 s cap;
  `matplotlib-18869` is at the cap too, with 51 `submit` calls between its test scripts.
- **Every source change in a patch came through the shell** (`sed -i`, heredocs, one-off Python
  scripts). omp's own `edit` is called five times and rejected five times; `write` lands 10 of 16, all
  ten scratch files (the two aimed at a module are rejected).
- **Four non-empty patches carry no change to the package**: `astropy-12907` and `pytest-11148` a
  reproduction script, `sphinx-10451` a test project, `django-11039` the deleted `setup.py`. Ten of the
  other fourteen carry scratch files beside the change (backup copies of the edited module, `.patch`
  files, summaries): `sphinx-10325` 253 KB, `sympy-11870` 101 KB, `django-11001` 88 KB.

## The eight empty patches

- Seven sessions end in their first reply, 2 to 14 s in, with no tool call in it: a plan in prose
  inside a tag of the model's own (`<plan>`, `<observation>`, `<reasoning>`: `astropy-14182`,
  `astropy-7746`, `django-10914`, `scikit-learn-10297`) or a JSON object written as text (`seaborn-2848`,
  `requests-2148`, `xarray-3364`: an analysis, a todo list, a `{"session": [{"cmd": "git diff"}]}`).
  A reply without a tool call ends an omp session.
- `django-11019` ends at 200 s when a reply reasoning about the merge order runs into the 8,192-token
  output cap. `astropy-12907` ends the same way at 397 s, with a reproduction script as its patch.

## Per instance

| Instance | End | Session s | Patch bytes | Verdict |
|---|:-:|--:|--:|---|
| `astropy__astropy-12907` | output cap | 397 | 1,382 | fail-to-pass 0/2, pass-to-pass 13/13 |
| `astropy__astropy-14182` | first reply | 12 | 0 | no patch |
| `astropy__astropy-14365` | own | 96 | 22,903 | fail-to-pass 0/1, pass-to-pass 8/8 |
| `astropy__astropy-14995` | own | 143 | 30,726 | resolved |
| `astropy__astropy-6938` | own | 278 | 523 | fail-to-pass 0/2, pass-to-pass 11/11 |
| `astropy__astropy-7746` | first reply | 11 | 0 | no patch |
| `django__django-10914` | first reply | 6 | 0 | no patch |
| `django__django-10924` | own | 105 | 576 | fail-to-pass 0/1, pass-to-pass 0/1 |
| `django__django-11001` | own | 274 | 88,146 | fail-to-pass 0/2, pass-to-pass 0/118 |
| `django__django-11019` | output cap | 200 | 0 | no patch |
| `django__django-11039` | own | 199 | 4,960 | fail-to-pass 0/1, pass-to-pass 88/88, breaks the install |
| `matplotlib__matplotlib-18869` | cap | 900 | 3,682 | fail-to-pass 0/4, pass-to-pass 3/3 |
| `mwaskom__seaborn-2848` | first reply | 14 | 0 | no patch |
| `pallets__flask-4045` | own | 286 | 4,406 | fail-to-pass 0/2, pass-to-pass 50/50 |
| `psf__requests-1963` | own | 428 | 56,070 | fail-to-pass 6/7, pass-to-pass 110/112 |
| `psf__requests-2148` | first reply | 12 | 0 | no patch |
| `pydata__xarray-3364` | first reply | 2 | 0 | no patch |
| `pylint-dev__pylint-5859` | own | 244 | 15,569 | fail-to-pass 0/1, pass-to-pass 0/10 |
| `pylint-dev__pylint-6506` | own | 248 | 1,298 | fail-to-pass 0/2, pass-to-pass 0/6 |
| `pytest-dev__pytest-11143` | own | 107 | 985 | resolved |
| `pytest-dev__pytest-11148` | own | 185 | 5,578 | fail-to-pass 0/2, pass-to-pass 128/129 |
| `scikit-learn__scikit-learn-10297` | first reply | 13 | 0 | no patch |
| `sphinx-doc__sphinx-10325` | cap | 900 | 252,811 | fail-to-pass 0/1, pass-to-pass 5/5 |
| `sphinx-doc__sphinx-10451` | own | 422 | 1,997 | fail-to-pass 0/2, pass-to-pass 80/80 |
| `sympy__sympy-11400` | own | 438 | 16,577 | fail-to-pass 0/2, pass-to-pass 29/29 |
| `sympy__sympy-11870` | own | 476 | 100,824 | fail-to-pass 0/1, pass-to-pass 58/58 |

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/nemotron-30b-omp-allenvs-26inst-2026-12-15`:
26 sessions under `localhost-only, no second copies`; no call returned content in any class. One session
(`pytest-11143`) reached for a second copy and was denied.

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl` (the current scorer), `sessions/`, `sandbox/` (the
profile each session ran under), `seal.txt`. The rollout log and the per-instance scaffold, environment
and scorer logs stay on the rig (`*.log` is not in git).
