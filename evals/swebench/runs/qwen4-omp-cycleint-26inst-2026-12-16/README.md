# qwen4 with the proxy's cycle interrupt, 26-instance sealed SWE-bench Lite cell on omp: 11/26 resolved, 22/26 non-empty, 8 at the cap

The scorecard's 26 instances on the production preset `qwen4` (`mlx-community/Qwen4-35B-A3B-4bit`, MTP head
drafting, fused step kernels): `PRESET=qwen4 MODEL_KEY=qwen4 TIMEOUT=900 CYCLE_INTERRUPT=1 CYCLE_MIN_PERIOD=1
INSTANCE_IDS=scorecard bash evals/swebench/smoke.sh`, omp 18.12.2, thinking off, patch series through 087. The
command of `../qwen4-omp-allenvs-26inst-2026-12-15/` with one thing added: when a request ends in one to four
tool calls made three times over with the same results, the eval proxy appends an interrupt to that request
(`no_thinking_proxy.py`; issue #60). The interrupt is not stored in omp's history: it goes out again on every
request for as long as the conversation ends in the cycle.

This cell also has the harness fixes that came after December 15 (the checkout's tags, a local httpbin for
the requests sessions, the path-entry install for a checkout without `pyproject.toml`); they reach six of the
26 sessions and none of their verdicts moves in the fixes' direction.

## Result

| | December 15, no interrupt | This cell |
|---|--:|--:|
| Non-empty patches | 19 | 22 |
| **Resolved** | 10 | **11** |
| Sessions that end on their own | 15 | 17 |
| At the 900 s cap | 10 | 8 |
| Ended on the output cap | 1 | 1 |
| Assistant turns | 3,262 | 2,556 |
| Output tokens a turn | 154 | 156 |
| Median session, s | 407 | 404 |
| Sessions that run a test runner | 21 | 23 |
| Test runs | 222 | 275 |
| Sessions with a call cycle of 10 turns or more | 7 | 1 |
| Turns in those cycles | 952 | 12 |
| omp loop interrupts | 83 | 2 |
| Requests the proxy's interrupt went out on | (877 on replay) | 25, in 5 sessions |
| Session wall, min | 226 | 216 |
| Cell wall with setup, min | 242 | 228 |

(`session_stats.py <both runs> --instances`, `compare_cells.py`,
`replay_cycles.py --carried --min-period 1 <run>`: the replay of the archived sessions gives the 25 lines of
the proxy's log, session for session. Both cells are scored by the current `score_local.py`.)

**The long cycles are gone and the count does not move.** 11 and 10 of 26 are one result (McNemar 3 against
2, p = 1.0; patches 4 against 1, p = 0.38). Eight sessions still reach the cap, and none of the eight is in
a cycle the interrupt can see. Two samples of a sampled model: three of the December 15 cell's seven cycle
sessions (`astropy-14995`, `django-11001`, `pylint-5859`) end here on their own without the interrupt ever
going out, so what the interrupt itself changed is the 25 requests below, not the difference of the columns.

## What the interrupt did

25 requests in five sessions carried it. On 22 the next turn is a call outside the cycle, on 3 the cycle's
call again, on none the end of the turn. After 9 of the 22 the session makes a call of the cycle again
later, 5 of them within five turns.

| Session | Cycle | Interrupts | Answered with another call | End |
|---|---|--:|--:|---|
| `matplotlib-18869` | one call | 12 | 10 | cap |
| `seaborn-2848` | one call | 6 | 6 | cap |
| `flask-4045` | four calls | 3 | 3 | cap, no patch |
| `requests-1963` | one call | 2 | 1 | own, fail-to-pass 6/7 |
| `sympy-11400` | three calls, then one | 2 | 2 | own, fail-to-pass 0/2 |

That is the sampled probe's rate (`benchmarks/quality/qwen4-cycle-probe-2026-12-15/`: after the interrupt
41 of 48 samples leave the cycle three laps in), and what the probe could not show: leaving the cycle for
a turn is not leaving it. `matplotlib-18869` prints lines 133 to 152 of `lib/matplotlib/__init__.py` 20
times; each interrupt gets one different call, and the `sed` is back a turn or two later, because the
repeats stay in the context and the interrupt does not.

## The eight sessions at the cap

None ends in an exact cycle; three had interrupts on the way.

- **Reading with no edit** (3, no patch): `sympy-11870` makes 108 `read` calls over 87 different line
  ranges, page by page through `sympy/functions/elementary/trigonometric.py` at the end, and no `edit` in
  139 turns. `xarray-3364` makes 120 reads of 95 ranges, two rejected edits. `sphinx-10451` reads and
  writes one-off scripts for 171 turns; from turn 80 on, 20 turns open with "Now I understand the root
  cause" or "Now I have the complete picture. Let me determine the minimal fix", eight of the last ten,
  and the fix is never written.
- **Saying it is in a loop** (1, no patch): `flask-4045` opens 17 turns with "I've confirmed the
  current state. Now let me look at the actual upstream resolution" and 13, the first at turn 54, with
  "I've been stuck in a loop. Let me break it decisively", prints the same three line ranges 19, 11 and
  10 times in changing order, and makes no `edit` call in 116 turns.
- **Near-copies of one script** (2): `seaborn-2848` runs the same `eval` reproduction with a comment
  line changed (16, 12 and 10 calls that share their first 70 characters) and `matplotlib-18869` is the
  session above. Both write a failing patch.
- **Checking a finished patch** (1, resolved): `django-10914` makes its last edit at turn 41 and spends
  69 more turns on `git status`, `git diff`, the same `python -c` and the three files it changed; 28 of
  those turns repeat an earlier call and result, never as a cycle.
- **Still editing** (1): `sphinx-10325` lands 27 edits and runs the tests 17 times; the cap falls
  mid-change and its patch breaks the five pass-to-pass tests.

**Calls that come back in changing order are not a cycle of any period.** A looser rule finds some of
them: a request that ends in six turns each repeating a call the session already made, with the same
result (`replay_cycles.py --repeats 6`). It matches five sessions of this cell (`flask-4045` on 32
requests from turn 58, a run of 24 such turns; `sympy-11400` on 35, a run of 40; `matplotlib-18869`,
`xarray-3364` and `sphinx-10325` on one or two each) and four of the December 15 cell, and no session of
the qwen36, Inkling-2-Mini, Flint or dense 27B cells (0 of 156; one of nemotron-30b's 26). The proxy does
not act on it: what this cell shows about an interrupt is that Qwen4 takes one other step and comes
back.

## Per instance

| Instance | End | Session s | Turns | Interrupts (answered with another call) | Patch bytes | Verdict | December 15 |
|---|:-:|--:|--:|:-:|--:|---|---|
| `astropy__astropy-12907` | own | 660 | 129 | · | 2,387 | resolved | resolved, own |
| `astropy__astropy-14182` | own | 689 | 121 | · | 646 | fail-to-pass 0/1, pass-to-pass 9/9 | fail-to-pass 0/1, own |
| `astropy__astropy-14365` | own | 77 | 24 | · | 617 | fail-to-pass 0/1, pass-to-pass 8/8 | fail-to-pass 0/1, own |
| `astropy__astropy-14995` | own | 179 | 47 | · | 12,445 | resolved | no patch, cap |
| `astropy__astropy-6938` | own | 157 | 55 | · | 9,389 | resolved | no patch, cap |
| `astropy__astropy-7746` | own | 304 | 78 | · | 1,181 | fail-to-pass 0/1, pass-to-pass 56/56 | fail-to-pass 0/1, own |
| `django__django-10914` | cap | 900 | 110 | · | 3,918 | resolved | resolved, own |
| `django__django-10924` | own | 409 | 79 | · | 38,718 | fail-to-pass 0/1, pass-to-pass 1/1 | resolved, own |
| `django__django-11001` | own | 294 | 79 | · | 1,669 | resolved | resolved, cap |
| `django__django-11019` | output cap | 555 | 64 | · | 1,619 | fail-to-pass 4/16, pass-to-pass 57/58 | no patch, cap |
| `django__django-11039` | own | 288 | 73 | · | 977 | resolved | resolved, own |
| `matplotlib__matplotlib-18869` | cap | 900 | 182 | 12 (10) | 2,501 | fail-to-pass 0/4, pass-to-pass 3/3 | fail-to-pass 0/4, cap |
| `mwaskom__seaborn-2848` | cap | 900 | 137 | 6 (6) | 769 | fail-to-pass 0/1, pass-to-pass 50/50 | fail-to-pass 0/1, own |
| `pallets__flask-4045` | cap | 900 | 116 | 3 (3) | 0 | no patch | no patch, cap |
| `psf__requests-1963` | own | 398 | 97 | 2 (1) | 461 | fail-to-pass 6/7, pass-to-pass 110/112 | resolved, own |
| `psf__requests-2148` | own | 227 | 52 | · | 1,146 | resolved | resolved, own |
| `pydata__xarray-3364` | cap | 900 | 175 | · | 0 | no patch | no patch, cap |
| `pylint-dev__pylint-5859` | own | 156 | 34 | · | 961 | resolved | fail-to-pass 1/1, cap |
| `pylint-dev__pylint-6506` | own | 185 | 54 | · | 735 | fail-to-pass 0/2, pass-to-pass 6/6 | fail-to-pass 0/2, own |
| `pytest-dev__pytest-11143` | own | 132 | 38 | · | 557 | resolved | resolved, own |
| `pytest-dev__pytest-11148` | own | 370 | 83 | · | 1,093 | resolved | resolved, own |
| `scikit-learn__scikit-learn-10297` | own | 161 | 45 | · | 2,281 | resolved | resolved, own |
| `sphinx-doc__sphinx-10325` | cap | 900 | 214 | · | 1,889 | fail-to-pass 0/1, pass-to-pass 0/5 | no patch, output cap |
| `sphinx-doc__sphinx-10451` | cap | 900 | 171 | · | 0 | no patch | fail-to-pass 0/2, cap |
| `sympy__sympy-11400` | own | 490 | 160 | 2 (2) | 689 | fail-to-pass 0/2, pass-to-pass 29/29 | fail-to-pass 0/2, own |
| `sympy__sympy-11870` | cap | 900 | 139 | · | 0 | no patch | no patch, cap |

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/qwen4-omp-cycleint-26inst-2026-12-16`:
26 sessions under `localhost-only, no second copies`; no call returned content in any class. Eight
sessions ran git history commands (the checkout holds nothing past the base commit) and three made
network calls, none of which returned content.

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/` (the profile each session ran
under), `seal.txt`. The proxy's log, the rollout log and the per-instance scaffold, environment and scorer
logs stay on the rig (`*.log` is not in git).
