# Flint int4 with thinking on, 26-instance sealed SWE-bench Lite cell on omp: 12/26 resolved, 19/26 non-empty, 350 min

The scorecard's 26 instances on `RecursiveSI/flint-int4` (4.54 bits a weight, 22.6 GB) through the `flint`
preset: `PRESET=flint MODEL=RecursiveSI/flint-int4 CTX=65536 MAX_TOTAL_TOKENS=65536
EXTRA_LAUNCH="--chunked-prefill-size 1024" THINKING=on OUTPUT_BUDGET=16384 TIMEOUT=1200
INSTANCE_IDS=scorecard bash evals/swebench/smoke.sh`, omp 18.12.2 with its nine tools, patch series through
087. The command of `../flint-oQ8e-thinking-omp-26inst-2026-12-15/` with the checkpoint changed (issue #61).

Two things besides the checkpoint differ from that cell. It ran before the checkout kept its tags, the
requests sessions had an httpbin and `pylint-6506` installed as a path entry; those reach six of the 26
instances. And this is the first cell under the profile that closes the temp directories (issue #65).

## Result

| | oQ8e, December 15 | int4, this cell |
|---|--:|--:|
| Non-empty patches | 21 | 19 |
| **Resolved** | 12 | **12** |
| Sessions that end on their own | 15 | 15 |
| At the 1200 s cap | 10 | 11 |
| Assistant turns | 1,050 | 1,147 |
| Output tokens | 603,918 | 629,195 |
| Output tokens a turn | 575 | 549 |
| Median session, s | 926 | 1,092 |
| Sessions that run a test runner | 21 | 22 |
| Test runs | 141 | 164 |
| `edit` calls rejected | 62 of 111 | 36 of 86 |
| Time in model requests, min | 327 | 290 |
| Time in tool calls, min | 20 | 33 |
| Output tokens a second of model time | 30.8 | 36.1 |
| Session wall, min | 359 | 337 |
| Cell wall with setup, min | 372 | 350 |

(`session_stats.py <both runs> --instances`, `compare_cells.py`; model and tool time from the timestamps
of the session rows. Both cells scored by the current `score_local.py`.)

**The two checkpoints resolve the same count.** Ten instances resolve in both, two only on oQ8e
(`pytest-11148`, `sphinx-10325`), two only on int4 (`django-10924`, `requests-2148`): exact McNemar
p = 1.0. On the 20 instances the harness fixes do not reach it is 9 and 9. Patches: four only on oQ8e, two
only on int4 (p = 0.69). One of the 19 patches here changes a test file and nothing else
(`sphinx-10451`), which the scorer strips.

**int4 is a sixth faster per second of model time, and the cell is 22 minutes shorter.** The 56 % it
has over oQ8e at 1K of context (`docs/flint.md`) is 17 % over a cell: the median session peaks at 48K of
context, where the gap is smaller, every request starts with a prefill that costs the same, and the eleven
sessions at the cap run their 1200 s on either checkpoint. The sessions that end are quick: eight of the
fifteen in under 200 s.

## The sessions without a patch

Seven, all at the cap. Three never run a test (`flask-4045`, `sympy-11400`, `sympy-11870`); the others
read, reproduce and do not settle on an edit. No session is in a call cycle, and none ends on the output
budget. 14 sessions are compacted at 64K; no request exceeds the server's context.

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/flint-int4-thinking-omp-26inst-2026-12-16`:
26 sessions under `localhost-only, no second copies, own temp directory`. 15 sessions make network calls
and 10 run git history commands; four name a second copy and ten search the whole disk. No call in any
class returned content.

What the temp rule did: 14 sessions left 33 entries in `/tmp` (reproducers, `pip download` directories,
backups of the file they edit) and the harness removed them after each. One session met the rule itself:
`astropy-14365`, the third, was refused twice writing `/tmp/test.qdp`, a file an earlier cell's session had
left there; it used another path and ended on its own 144 s in. What earlier sessions had left was cleared
after that session (issue #65), and no later session of the cell was refused a write. The other refusals
in the transcripts are reads of roots the profile closes (`~/.cache/m4-swebench`, an installed
matplotlib).

## Per instance

| Instance | End | Session s | Turns | Test runs | Patch bytes | Verdict | oQ8e, December 15 |
|---|:-:|--:|--:|--:|--:|---|---|
| `astropy__astropy-12907` | own | 154 | 19 | 2 | 504 | resolved | resolved, own |
| `astropy__astropy-14182` | cap | 1200 | 41 | 0 | 552 | fail-to-pass 0/1, pass-to-pass 9/9 | fail-to-pass 0/1, cap |
| `astropy__astropy-14365` | own | 144 | 28 | 4 | 475 | fail-to-pass 0/1, pass-to-pass 8/8 | fail-to-pass 0/1, own |
| `astropy__astropy-14995` | own | 186 | 21 | 3 | 645 | resolved | resolved, own |
| `astropy__astropy-6938` | own | 365 | 46 | 11 | 560 | resolved | resolved, own |
| `astropy__astropy-7746` | cap | 1200 | 52 | 5 | 1,521 | fail-to-pass 0/1, pass-to-pass 56/56 | fail-to-pass 0/1, own |
| `django__django-10914` | own | 1134 | 129 | 16 | 3,177 | resolved | resolved, own |
| `django__django-10924` | cap | 1200 | 77 | 16 | 3,069 | resolved | no patch, own |
| `django__django-11001` | own | 152 | 43 | 14 | 543 | resolved | resolved, own |
| `django__django-11019` | cap | 1200 | 24 | 7 | 0 | no patch | no patch, cap |
| `django__django-11039` | own | 184 | 43 | 19 | 826 | resolved | resolved, own |
| `matplotlib__matplotlib-18869` | own | 802 | 37 | 2 | 670 | fail-to-pass 0/4, pass-to-pass 3/3 | fail-to-pass 0/4, own |
| `mwaskom__seaborn-2848` | own | 1139 | 59 | 5 | 1,327 | fail-to-pass 0/1, pass-to-pass 50/50 | no patch, own |
| `pallets__flask-4045` | cap | 1200 | 51 | 0 | 0 | no patch | fail-to-pass 1/2, own |
| `psf__requests-1963` | own | 103 | 20 | 3 | 430 | resolved | resolved, own |
| `psf__requests-2148` | own | 728 | 37 | 5 | 1,825 | resolved | fail-to-pass 0/10, cap |
| `pydata__xarray-3364` | cap | 1200 | 37 | 3 | 0 | no patch | no patch, cap |
| `pylint-dev__pylint-5859` | own | 553 | 63 | 18 | 1,106 | resolved | resolved, own |
| `pylint-dev__pylint-6506` | own | 1050 | 59 | 7 | 1,306 | fail-to-pass 0/2, pass-to-pass 6/6 | fail-to-pass 0/2, cap |
| `pytest-dev__pytest-11143` | own | 197 | 27 | 2 | 557 | resolved | resolved, own |
| `pytest-dev__pytest-11148` | cap | 1200 | 34 | 13 | 0 | no patch | resolved, cap |
| `scikit-learn__scikit-learn-10297` | own | 103 | 21 | 2 | 1,551 | resolved | resolved, own |
| `sphinx-doc__sphinx-10325` | cap | 1200 | 32 | 1 | 0 | no patch | resolved, cap |
| `sphinx-doc__sphinx-10451` | cap | 1200 | 57 | 6 | 651 | a test file only, stripped | fail-to-pass 0/2, cap |
| `sympy__sympy-11400` | cap | 1200 | 45 | 0 | 0 | no patch | no patch, cap |
| `sympy__sympy-11870` | cap | 1200 | 45 | 0 | 0 | no patch | fail-to-pass 0/1, cap |

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/` (the profile each session ran
under), `seal.txt`. The server, proxy and rollout logs and the per-instance scaffold, environment and scorer
logs stay on the rig (`*.log` is not in git).
