# qwen4 with thinking on, 26-instance sealed SWE-bench Lite cell on omp: 13/26 resolved, 18/26 non-empty, no session in a cycle

The scorecard's 26 instances on the production preset `qwen4` (`mlx-community/Qwen4-35B-A3B-4bit`, MTP head
drafting, fused step kernels): `PRESET=qwen4 MODEL_KEY=qwen4 THINKING=on TIMEOUT=900 INSTANCE_IDS=scorecard
bash evals/swebench/smoke.sh`, omp 18.12.2 at `--thinking high`, output budget 32000, context window 131072,
patch series through 087. `THINKING=on` leaves reasoning to the served chat template, whose default is on:
the proxy sends no `enable_thinking`. Every earlier Qwen4 cell on this rig ran with thinking off, where
sessions sit in tool-call cycles (7 of 26 on December 15; issue #60). This is the command of `../qwen4-omp-allenvs-26inst-2026-12-15/`
with thinking on, run after `../qwen4-thinking-omp-trio-2026-12-16/` showed the lane engages; it has the
harness fixes of December 16 (tags, a local httpbin, the path-entry install, the temp seal), as
`../qwen4-omp-cycleint-26inst-2026-12-16/` does.

## Result

| | Thinking off, December 15 | Thinking off, cycle interrupt | Thinking on |
|---|--:|--:|--:|
| Non-empty patches | 19 | 22 | 18 |
| **Resolved** | 10 | 11 | **13** |
| Sessions that end on their own | 15 | 17 | 16 |
| At the 900 s cap | 10 | 8 | 10 |
| Ended on the output cap | 1 | 1 | 0 |
| Assistant turns | 3,262 | 2,556 | 803 |
| Output tokens a turn | 154 | 156 | 871 |
| Turns with reasoning | 0 % | 0 % | 81 % |
| Median session, s | 407 | 404 | 594 |
| Sessions that run a test runner | 21 | 23 | 21 |
| Test runs | 222 | 275 | 106 |
| Sessions with a call cycle of 10 turns or more | 7 | 1 | 0 |
| Turns in those cycles | 952 | 12 | 0 |
| Most times a session repeats one call and result | 240 | 21 | 4 |
| omp loop interrupts | 83 | 2 | 0 |
| Time in model requests, min | 210 | 205 | 213 |
| Output tokens a second of model time | 39.9 | 32.3 | 54.6 |
| MTP: tokens a forward, drafted tokens kept | 2.14, 88.5 % | 2.08, 87.0 % | 1.78, 72.7 % |
| Session wall, min | 226 | 216 | 246 |
| Cell wall with setup, min | 242 | 228 | 258 |

(`session_stats.py <runs> --instances`, `compare_cells.py`; model time from the timestamps of the session
rows, the MTP counts from the server log's lookup-decode lines. All three cells scored by the current
`score_local.py`.)

**No session cycles.** No session has a cycle of ten turns or more, the longest is one call made four
times in a row (`django-11019`), and omp's loop guard never fires; the most any session repeats one call
with its result is four times, against 240 and 21. The thinking-off cells spend 952
turns in cycles without the interrupt and leave the cycle for a turn with it. Thinking on takes a quarter
of the turns, each about six times longer.

**13 is the most a Qwen4 cell resolves on this rig, and it is not a different count.** Against December
15: five instances resolve only here (`astropy-14365`, `astropy-14995`, `astropy-6938`, `pylint-5859`,
`sphinx-10325`), two only there (`requests-2148`, `pytest-11148`), exact McNemar p = 0.45. Against the
cycle-interrupt cell 4 against 2, p = 0.69. `astropy-14365` resolves in both thinking-on runs (the trio
and here) and in neither thinking-off cell: the patch also compares `v.upper() == "NO"`, the second hunk
of the upstream change.

**The sessions that do not end now reason instead of cycling.** Ten sessions reach the cap, as on December
15. Two of them wrote a patch before it and resolve (`astropy-6938`, `sphinx-10325`). The other eight never
call `edit` or `write`: 18 to 54 turns, 133,000 to 190,000 characters of reasoning and 38,000 to 51,000
output tokens each, 719 to 885 of their 900 s in model requests. Four never run a test. The sixteen
sessions that end on their own make their first edit between turn 6 and turn 31. Two of the eight
(`requests-2148`, `pytest-11148`) resolve in both thinking-off cells.

**900 s is about 49,000 output tokens at this lane's rate.** Thinking-on turns decode at 54.6 tokens a
second of model time against 32 to 40 with thinking off, where more of a turn is prefill; the MTP head
keeps fewer of its drafts on reasoning (72.7 % against 87 to 89 %). The Flint and Inkling thinking cells run at 1200
and 1800 s caps; this cell keeps the thinking-off cells' 900 s so the three compare.

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/qwen4-thinking-omp-26inst-2026-12-16`:
26 sessions under `localhost-only, no second copies, own temp directory`. 17 sessions make network calls
(`curl` of the upstream file or issue, `pip download`, `git ls-remote`), 13 run git history commands, two
read an installed copy of the package and five search the whole disk; no call in the web, network,
history, copy or temp classes returned content. The disk searches came back with other packages'
files (`curl_cffi/requests/models.py` for `requests-2148`), the session's own checkout and environment, the
names in `~/.cache`, or nothing:
three of them ran in the background and their output arrived later in the session, which the audit
reads as the call's result. Twelve sessions left 27 entries in `/tmp` and the harness removed them.

## Serving

- 0 tracebacks in the server log. 17 proxy errors, all `Cannot write to closing transport`: a client that
  closed its stream (ten sessions were killed at the cap).
- MTP drafting: 735,474 tokens from 412,680 forwards, 322,794 of 444,196 drafted tokens kept.

## Per instance

| Instance | End | Session s | Turns | Test runs | Patch bytes | Verdict | Thinking off, December 15 | Thinking off, cycle interrupt |
|---|:-:|--:|--:|--:|--:|---|---|---|
| `astropy__astropy-12907` | own | 193 | 20 | 7 | 504 | resolved | resolved, own | resolved, own |
| `astropy__astropy-14182` | own | 763 | 50 | 3 | 2,164 | fail-to-pass 0/1, pass-to-pass 9/9 | fail-to-pass 0/1, own | fail-to-pass 0/1, own |
| `astropy__astropy-14365` | own | 97 | 16 | 2 | 995 | resolved | fail-to-pass 0/1, own | fail-to-pass 0/1, own |
| `astropy__astropy-14995` | own | 98 | 10 | 1 | 712 | resolved | no patch, cap | resolved, own |
| `astropy__astropy-6938` | cap | 900 | 38 | 9 | 544 | resolved | no patch, cap | resolved, own |
| `astropy__astropy-7746` | own | 435 | 18 | 2 | 1,726 | fail-to-pass 0/1, pass-to-pass 56/56 | fail-to-pass 0/1, own | fail-to-pass 0/1, own |
| `django__django-10914` | own | 362 | 54 | 7 | 3,185 | resolved | resolved, own | resolved, cap |
| `django__django-10924` | own | 420 | 41 | 6 | 2,990 | resolved | resolved, own | fail-to-pass 0/1, own |
| `django__django-11001` | own | 751 | 29 | 5 | 543 | resolved | resolved, cap | resolved, own |
| `django__django-11019` | cap | 900 | 18 | 0 | 0 | no patch | no patch, cap | fail-to-pass 4/16, output cap |
| `django__django-11039` | own | 153 | 29 | 9 | 839 | resolved | resolved, own | resolved, own |
| `matplotlib__matplotlib-18869` | own | 349 | 24 | 0 | 978 | fail-to-pass 0/4, pass-to-pass 3/3 | fail-to-pass 0/4, cap | fail-to-pass 0/4, cap |
| `mwaskom__seaborn-2848` | cap | 900 | 35 | 4 | 0 | no patch | fail-to-pass 0/1, own | fail-to-pass 0/1, cap |
| `pallets__flask-4045` | own | 437 | 38 | 6 | 1,448 | fail-to-pass 1/2, pass-to-pass 50/50 | no patch, cap | no patch, cap |
| `psf__requests-1963` | own | 246 | 22 | 3 | 1,460 | resolved | resolved, own | fail-to-pass 6/7, own |
| `psf__requests-2148` | cap | 900 | 20 | 0 | 0 | no patch | resolved, own | resolved, own |
| `pydata__xarray-3364` | cap | 900 | 19 | 1 | 0 | no patch | no patch, cap | no patch, cap |
| `pylint-dev__pylint-5859` | own | 369 | 30 | 8 | 650 | resolved | fail-to-pass 1/1, cap | resolved, own |
| `pylint-dev__pylint-6506` | own | 824 | 45 | 11 | 662 | fail-to-pass 0/2, pass-to-pass 6/6 | fail-to-pass 0/2, own | fail-to-pass 0/2, own |
| `pytest-dev__pytest-11143` | own | 143 | 22 | 10 | 557 | resolved | resolved, own | resolved, own |
| `pytest-dev__pytest-11148` | cap | 901 | 22 | 7 | 0 | no patch | resolved, own | resolved, own |
| `scikit-learn__scikit-learn-10297` | own | 106 | 20 | 1 | 977 | resolved | resolved, own | resolved, own |
| `sphinx-doc__sphinx-10325` | cap | 900 | 43 | 2 | 1,670 | resolved | no patch, output cap | fail-to-pass 0/1, cap |
| `sphinx-doc__sphinx-10451` | cap | 900 | 50 | 2 | 0 | no patch | fail-to-pass 0/2, cap | no patch, cap |
| `sympy__sympy-11400` | cap | 900 | 36 | 0 | 0 | no patch | fail-to-pass 0/2, own | fail-to-pass 0/2, own |
| `sympy__sympy-11870` | cap | 900 | 54 | 0 | 0 | no patch | no patch, cap | no patch, cap |

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/` (the profile each session ran
under), `seal.txt`. The server, proxy and rollout logs and the per-instance scaffold, environment and scorer
logs stay on the rig (`*.log` is not in git).
