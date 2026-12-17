# qwen36 with omp's replace edit format, 26-instance sealed SWE-bench Lite cell on omp: 12/26 resolved, 25/26 non-empty, 85 min (issue #68)

The command of `../qwen36-omp-allenvs-26inst-2026-12-16/` a day later with one change: omp's `edit` tool in its
`replace` format instead of its default, hashline.
`PRESET=qwen36 TIMEOUT=900 INSTANCE_IDS=scorecard PI_EDIT_VARIANT=replace bash evals/swebench/smoke.sh`, omp
18.12.2, thinking off, every test environment built, patch series through 087. The rollout header records
`edit=replace`.

Hashline edits name a file by `[PATH#HASH]` and lines by anchors from the last read, with hunk headers
(`PUT N.=M:`, `CUT N.=M`) before the body. Replace edits send `old_string` and `new_string`. omp already
switches Kimi, MiniMax and DeepSeek to replace.

## Result

| | Hashline (December 16) | Replace (this cell) |
|---|--:|--:|
| Non-empty patches | 25 | 25 |
| **Resolved** | 12 | **12** |
| Sessions that end on their own | 24 | 25 |
| At the 900 s cap | 1 | 1 |
| Ended on the output cap | 1 | 0 |
| `edit` calls | 208 | 91 |
| **`edit` calls rejected** | **123** | **6** |
| Sessions with a rejected `edit` | 22 | 1 |
| Tool calls | 1,282 | 947 |
| `read` calls | 346 | 264 |
| Assistant turns | 1,237 | 911 |
| Output tokens | 230,661 | 206,164 |
| Median session, s | 146 | 75 |
| Test runs | 158 | 166 |
| Session wall, min | 83 | 72 |
| Cell wall with setup, min | 96 | 85 |

(`session_stats.py <both runs> --instances --rejected edit`, `compare_cells.py`.)

**The edit format stops costing turns.** Under hashline 22 of 26 sessions have an edit rejected, 63 times for
a body line with no hunk header above it and 51 for an input that does not open with `[PATH#HASH]`; the
model reads the file again and retries. Under replace 25 sessions edit and one has a rejection: all six
rejections are in `xarray-3364` (three `old_string`s that match nothing closely enough, two edits that
change nothing, one string found more than once). 15 of the 25 sessions that edit make one or two `edit`
calls. The cell takes 326 fewer turns, more than the 117 fewer rejections: 82 fewer reads, 77 fewer shell
calls and 39 fewer todo updates go with them.

**The resolve count does not move.** Nine instances resolve in both cells, three only here
(`astropy-12907`, `django-11001`, `pytest-11148`) and three only under hashline (`astropy-6938`,
`django-10924`, `xarray-3364`): exact McNemar p = 1.00. The two hashline cells before it (December 15, and
December 16 with three harness fixes) resolve 10 and 12 and are six instances apart, so a swing of this
size is the model's own. Of the six moves, two
touch the edit format: `xarray-3364` resolves under hashline with 11 edits (3 rejected) and here spends its
900 s on 31 replace edits to `concat.py` and ends with fail-to-pass 0/2; `pytest-11148` ends with no patch
under hashline (a reply that ran into the output budget) and resolves here with one edit after 34 test
runs. `seaborn-2848` writes no patch: the session reads the base commit's own message ("Fix PairGrid with
hue passed in map method (#2847)", the fix for an earlier issue), takes it for the fix it was asked to
write, runs that fix's test and stops after 29 s.

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/qwen36-omp-replace-26inst-2026-12-17`:
26 sessions under `localhost-only, no second copies, own temp directory`. Three sessions have a git-history
call (`git log --all`, `git show` of an ancestor): `pytest-11148` ten, `seaborn-2848` and `sympy-11400` two
each. The checkout holds only the base commit's ancestors, so none returned anything past the base. Three sessions left four entries in `/tmp`
and the harness removed them.

## Per instance

`edit` columns: calls (rejected).

| Instance | End | Session s | Turns | `edit` | Test runs | Patch bytes | Verdict | Hashline cell |
|---|:-:|--:|--:|--:|--:|--:|---|---|
| `astropy__astropy-12907` | own | 44 | 11 | 1 (0) | 1 | 504 | resolved | fail-to-pass 0/2; 3 (0) |
| `astropy__astropy-14182` | own | 367 | 79 | 6 (0) | 5 | 1,524 | fail-to-pass 0/1, pass-to-pass 9/9 | fail-to-pass 0/1; 9 (4) |
| `astropy__astropy-14365` | own | 40 | 12 | 1 (0) | 2 | 623 | fail-to-pass 0/1, pass-to-pass 8/8 | fail-to-pass 0/1; 2 (0) |
| `astropy__astropy-14995` | own | 23 | 7 | 1 (0) | 1 | 626 | resolved | resolved; 2 (1) |
| `astropy__astropy-6938` | own | 70 | 28 | 1 (0) | 5 | 514 | fail-to-pass 0/2, pass-to-pass 11/11 | resolved; 5 (5) |
| `astropy__astropy-7746` | own | 64 | 18 | 3 (0) | 2 | 1,249 | fail-to-pass 0/1, pass-to-pass 56/56 | fail-to-pass 0/1; 25 (18) |
| `django__django-10914` | own | 107 | 39 | 4 (0) | 8 | 3,551 | resolved | resolved; 10 (1) |
| `django__django-10924` | own | 108 | 39 | 2 (0) | 14 | 1,289 | fail-to-pass 0/1, pass-to-pass 1/1 | resolved; 8 (8) |
| `django__django-11001` | own | 87 | 30 | 1 (0) | 8 | 543 | resolved | fail-to-pass 0/2; 12 (10) |
| `django__django-11019` | own | 627 | 44 | 8 (0) | 5 | 8,665 | fail-to-pass 3/16, pass-to-pass 58/58 | fail-to-pass 2/16, at the cap; 19 (10) |
| `django__django-11039` | own | 72 | 28 | 1 (0) | 5 | 822 | resolved | resolved; 1 (0) |
| `matplotlib__matplotlib-18869` | own | 38 | 16 | 1 (0) | 0 | 657 | fail-to-pass 0/4, pass-to-pass 3/3 | fail-to-pass 0/4; 10 (8) |
| `mwaskom__seaborn-2848` | own | 29 | 9 | 0 (0) | 2 | 0 | no patch | fail-to-pass 0/1; 7 (3) |
| `pallets__flask-4045` | own | 127 | 37 | 1 (0) | 7 | 512 | fail-to-pass 1/2, pass-to-pass 50/50 | fail-to-pass 0/2; 18 (18) |
| `psf__requests-1963` | own | 47 | 15 | 1 (0) | 3 | 1,072 | resolved | resolved; 3 (3) |
| `psf__requests-2148` | own | 56 | 24 | 3 (0) | 5 | 1,204 | resolved | resolved; 7 (2) |
| `pydata__xarray-3364` | cap | 900 | 123 | 31 (6) | 14 | 7,885 | fail-to-pass 0/2, pass-to-pass 109/110 | resolved; 11 (3) |
| `pylint-dev__pylint-5859` | own | 78 | 28 | 1 (0) | 6 | 650 | resolved | resolved; 2 (1) |
| `pylint-dev__pylint-6506` | own | 53 | 19 | 2 (0) | 3 | 1,198 | fail-to-pass 0/2, pass-to-pass 6/6 | fail-to-pass 0/2; 3 (1) |
| `pytest-dev__pytest-11143` | own | 40 | 18 | 1 (0) | 8 | 557 | resolved | resolved; 3 (1) |
| `pytest-dev__pytest-11148` | own | 260 | 64 | 1 (0) | 34 | 553 | resolved | no patch, output cap; 0 (0) |
| `scikit-learn__scikit-learn-10297` | own | 62 | 18 | 4 (0) | 1 | 1,652 | resolved | resolved; 4 (2) |
| `sphinx-doc__sphinx-10325` | own | 115 | 33 | 2 (0) | 6 | 1,800 | resolved | resolved; 7 (1) |
| `sphinx-doc__sphinx-10451` | own | 460 | 74 | 5 (0) | 6 | 5,273 | fail-to-pass 0/2, pass-to-pass 80/80 | fail-to-pass 0/2; 11 (5) |
| `sympy__sympy-11400` | own | 102 | 36 | 5 (0) | 3 | 571 | fail-to-pass 0/2, pass-to-pass 29/29 | fail-to-pass 0/2; 8 (6) |
| `sympy__sympy-11870` | own | 364 | 62 | 4 (0) | 12 | 1,546 | fail-to-pass 0/1, pass-to-pass 58/58 | fail-to-pass 0/1; 18 (12) |

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/` (the profile each session ran
under), `seal.txt`. The server, proxy and rollout logs and the per-instance scaffold, environment and scorer
logs stay on the rig (`*.log` is not in git).
