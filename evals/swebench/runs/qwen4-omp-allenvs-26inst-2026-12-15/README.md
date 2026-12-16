# qwen4, 26-instance sealed SWE-bench Lite cell on omp with every test environment built: 10/26 resolved, 19/26 non-empty, 10 at the cap

> **Rescored 2026-12-16.** Three instances were scored again after two host defects in the local scorer
> were fixed (issue #64): httpbin.org answered the requests test suite with HTTP 429, and the editable
> install kept pylint from registering its checkers, so the dataset's own patch failed all three.
> `scores.jsonl` holds the new rows, `scores.before-host-fixes.jsonl` the old ones. The cell resolves
> **10/26** (8 before). The counts, comparisons and per-instance verdicts below are from before
> the rescoring.
>
> | Instance | Before | Now |
> |---|---|---|
> | `psf__requests-1963` | fail-to-pass 6/7, pass-to-pass 110/112 | resolved |
> | `psf__requests-2148` | fail-to-pass 9/10, pass-to-pass 118/118 | resolved |
> | `pylint-dev__pylint-6506` | fail-to-pass 0/2, pass-to-pass 5/6 | fail-to-pass 0/2, pass-to-pass 6/6 |

The scorecard's 26 instances on the production preset `qwen4` (`mlx-community/Qwen4-35B-A3B-4bit`, MTP head
drafting, context 131072): `PRESET=qwen4 MODEL_KEY=qwen4 TIMEOUT=900 INSTANCE_IDS=scorecard bash
evals/swebench/smoke.sh`, omp 18.12.2, thinking off, patch series through 086. The command of
`../qwen4-omp-26inst-2026-12-05/` and `../qwen4-omp-26inst-2026-12-15/` on the harness that

- builds all 26 test environments (`eval_env.py`, issue #56; `environments.md` is the preflight table from
  before the cell): the eight that never built here now do, `astropy-6938`, `astropy-7746` and
  `scikit-learn-10297` on an x86_64 Python 3.6 under Rosetta;
- commits the setup's own edits before the session starts, and captures the patch against that commit, so a
  session that commits its work keeps it (issue #57);
- leaves binary files out of the patch.

## Result

| | No environments (December 5) | 18 environments | This cell, 26 |
|---|--:|--:|--:|
| Sessions with a test environment | 0 | 18 | 26 |
| Non-empty patches | 21 | 23 | 19 |
| **Resolved** | 7 | 9 | **8** |
| Sessions that end on their own | 15 | 20 | 15 |
| At the 900 s cap | 11 | 6 | 10 |
| Ended on the output cap | 0 | 0 | 1 |
| Assistant turns | 3,184 | 2,370 | 3,262 |
| Output tokens a turn | 122 | 171 | 154 |
| Median session, s | 402 | 342 | 407 |
| Sessions that run a test runner | 8 | 16 | 21 |
| Test runs | 230 | 155 | 222 |
| Sessions with a call cycle of 10 turns or more | 6 | 2 | 7 |
| Turns in those cycles | 871 | 147 | 952 |
| omp loop interrupts | 7 | 15 | 83 |
| Session wall, min | 226 | 191 | 226 |

(`session_stats.py <the three runs> --instances`; all three scored by the current `score_local.py`. The
December 5 log reports 5 environments, none of which was still a venv. A call cycle is a stretch in which
every turn's calls equal those one to four turns earlier.)

**Test environments do not move Qwen4's count.** 7, 9 and 8 of 26 are one result: against the December 5
cell this one resolves `astropy-12907`, `django-10924` and `django-11001` and loses `pylint-5859` and
`sphinx-10325` (McNemar 3 against 2, p = 1.0); against the 18-environment cell 2 against 3 (p = 1.0). What
the environments change is what a session does with its time: 21 of 26 run a test runner, where 8 did. They
do not change how often a session fails to end: 10 at the cap, 7 of them in a call cycle.

Resolved: `astropy-12907`, `django-10914`, `django-10924`, `django-11001`, `django-11039`, `pytest-11143`,
`pytest-11148`, `scikit-learn-10297`. `astropy-12907` is the one-line upstream change in 275 s; without an
environment the same instance got a 2 KB patch that fails both target tests.

Setup took 15 min on top of the sessions (915 s; the three Rosetta environments 180 to 244 s each), so the
cell's wall is 242 min. `rollout_seconds` on a row is the session, `setup_seconds` the environment.

## Per instance

| Instance | End | Session s | Patch bytes | Verdict |
|---|:-:|--:|--:|---|
| `astropy__astropy-12907` | own | 275 | 504 | resolved |
| `astropy__astropy-14182` | own | 539 | 1,947 | fail-to-pass 0/1, pass-to-pass 9/9 |
| `astropy__astropy-14365` | own | 66 | 617 | fail-to-pass 0/1, pass-to-pass 8/8 |
| `astropy__astropy-14995` | cap | 900 | 0 | no patch |
| `astropy__astropy-6938` | cap | 900 | 0 | no patch |
| `astropy__astropy-7746` | own | 265 | 1,211 | fail-to-pass 0/1, pass-to-pass 56/56 |
| `django__django-10914` | own | 181 | 3,377 | resolved |
| `django__django-10924` | own | 406 | 1,276 | resolved |
| `django__django-11001` | cap | 900 | 543 | resolved |
| `django__django-11019` | cap | 900 | 0 | no patch |
| `django__django-11039` | own | 289 | 2,430 | resolved |
| `matplotlib__matplotlib-18869` | cap | 900 | 679 | fail-to-pass 0/4, pass-to-pass 3/3 |
| `mwaskom__seaborn-2848` | own | 471 | 108,137 | fail-to-pass 0/1, pass-to-pass 50/50 |
| `pallets__flask-4045` | cap | 900 | 0 | no patch |
| `psf__requests-1963` | own | 314 | 1,201 | fail-to-pass 6/7, pass-to-pass 110/112 |
| `psf__requests-2148` | own | 133 | 1,204 | fail-to-pass 9/10, pass-to-pass 118/118 |
| `pydata__xarray-3364` | cap | 900 | 0 | no patch |
| `pylint-dev__pylint-5859` | cap | 900 | 642 | fail-to-pass 1/1, pass-to-pass 9/10 |
| `pylint-dev__pylint-6506` | own | 295 | 1,336 | fail-to-pass 0/2, pass-to-pass 5/6 |
| `pytest-dev__pytest-11143` | own | 145 | 557 | resolved |
| `pytest-dev__pytest-11148` | own | 396 | 1,464 | resolved |
| `scikit-learn__scikit-learn-10297` | own | 153 | 930 | resolved |
| `sphinx-doc__sphinx-10325` | output cap | 240 | 0 | no patch |
| `sphinx-doc__sphinx-10451` | cap | 900 | 2,722 | fail-to-pass 0/2, pass-to-pass 80/80 |
| `sympy__sympy-11400` | own | 408 | 855 | fail-to-pass 0/2, pass-to-pass 29/29 |
| `sympy__sympy-11870` | cap | 900 | 0 | no patch |

## The seven empty patches

Six sessions reach the cap without an edit that survives, and one ends early:

- `astropy-14995`: 186 of 317 turns alternate two checks of a numpy mask expression. omp interrupts the
  repeated `eval` call three times; the model moves the same check to `bash python -c` and goes on.
- `xarray-3364`: 122 of 240 turns in a two-call cycle. `flask-4045`: 168 of its 247 calls are `read`, ending
  on two windows of `CHANGES.rst` read in turn.
- `sympy-11870`: the last 46 turns are one `eval` call with one result. omp's interrupt ("NEVER call `eval`
  with those arguments again this turn") is in the conversation 47 times.
- `astropy-6938`: 194 `bash` calls, no edit call at all. `django-11019`: ten `edit` calls, seven rejected by
  omp's hashline format; it takes its own work back with `git checkout --` nine times and ends with none.
- `sphinx-10325` ends at 240 s when a planning reply runs into the 8,192-token output cap with no tool call
  in it, which ends an omp session.

Two sessions loop after the work is done. `django-11001`: 441 of its 522 turns alternate `git diff` and
`sed -n '35,35p' compiler.py` ("Final diff"); its patch was already written and resolves.
`matplotlib-18869`: 124 turns of `git status`, `git diff`, the test file and a "Final verification" script
that prints "All checks passed!" each time.

Tool calls: `bash` 2,103 (435 `python`, 339 `git`, 324 `sed -n` windows), `eval` 506, `read` 410, `grep` 107,
`edit` 94, `glob` 38, `write` 18, `todo` 13.

`seaborn-2848` carries scratch files beside its change (`fix_axisgrid.py`, `fix_map_diag.py`, an
`axisgrid.py.backup` and seven test scripts): 108 KB of patch.

## The proxy's cycle interrupt, replayed

`python3 evals/swebench/replay_cycles.py <this run>` (no model): `CYCLE_INTERRUPT=1` would have fired in 4
sessions, first at turn 137 of `astropy-14995`, 73 of `django-11001`, 124 of `matplotlib-18869` and 109 of
`xarray-3364`. It asks for unchanged results, a duration in the output aside (`4 passed in 1.34s`), and
leaves one call repeated to omp's own guard. Whether Qwen4 heeds such an interrupt is open: it ignores
omp's own 46 times in `sympy-11870`. `probe_cycle_break.py` samples the next turn of these conversations
on a served model, as sent, with the interrupt appended, and with the repeated laps taken out.

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/qwen4-omp-allenvs-26inst-2026-12-15`:
26 sessions under `localhost-only, no second copies`; no call returned content in any class. Ten sessions
ran a git history command, which shows nothing past the base commit in an ancestor-only checkout
(`git log --all` prints the setup commit and the base commit's ancestors).

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl` (the current scorer), `sessions/`, `sandbox/` (the
profile each session ran under), `seal.txt`, `environments.md`. The rollout log and the per-instance
scaffold, environment and scorer logs stay on the rig (`*.log` is not in git).
