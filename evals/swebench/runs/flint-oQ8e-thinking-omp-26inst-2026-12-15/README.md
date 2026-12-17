# Flint oQ8e with thinking on, 26-instance sealed SWE-bench Lite cell on omp: 12/26 resolved, 21/26 non-empty, 15 sessions end on their own

> **Three sessions run again under the temp seal, 2026-12-16.** `astropy-14365`, `pylint-6506` and
> `sympy-11400` read what earlier sessions and an old rollout root had left in `/tmp` (issue #65):
> the first copied an edit staged in an old tree of its own instance. None of the three resolved
> here, and none does in `../flint-oQ8e-thinking-omp-sealed-rerun-2026-12-16/`, whose sessions
> replace them in the cell's summary. The counts stay 12/26 resolved and 21/26 non-empty.

> **Rescored 2026-12-16.** Three instances were scored again after two host defects in the local scorer
> were fixed (issue #64): httpbin.org answered the requests test suite with HTTP 429, and the editable
> install kept pylint from registering its checkers, so the dataset's own patch failed all three.
> `scores.jsonl` holds the new rows, `scores.before-host-fixes.jsonl` the old ones. The cell resolves
> **12/26** (11 before). The counts, comparisons and per-instance verdicts below are from before
> the rescoring.
>
> | Instance | Before | Now |
> |---|---|---|
> | `psf__requests-1963` | fail-to-pass 6/7, pass-to-pass 110/112 | resolved |
> | `pylint-dev__pylint-6506` | fail-to-pass 0/2, pass-to-pass 0/6 | fail-to-pass 0/2, pass-to-pass 6/6 |

The scorecard's 26 instances on the preset `flint` (`RecursiveSI/flint-oQ8e`, context 65536): `PRESET=flint
CTX=65536 MAX_TOTAL_TOKENS=65536 EXTRA_LAUNCH="--chunked-prefill-size 1024" THINKING=on OUTPUT_BUDGET=16384
TIMEOUT=1200 INSTANCE_IDS=scorecard bash evals/swebench/smoke.sh`, omp 18.12.2 with its nine tools, patch
series through 086. `THINKING=on` leaves reasoning to the served chat template (the proxy sends no
`enable_thinking`) and runs omp at `--thinking high`; every one of the 1,050 assistant turns carries a
reasoning block. The harness is the one of `../qwen4-omp-allenvs-26inst-2026-12-15/`: all 26 test
environments built, the setup committed before the session, the patch captured against that commit.

## Result

| | Thinking off, bash-only (November 8) | This cell |
|---|--:|--:|
| Thinking | forced off by the proxy | the template's default, on |
| Tools | `bash` | omp's nine |
| Sessions with a test environment | 5 | 26 |
| Session cap, s | 1800 | 1200 |
| Non-empty patches | 5 | 21 |
| **Resolved** | 0 | **11** |
| Sessions that end on their own | 0 | 15 |
| At the cap | 26 | 10 |
| Assistant turns | 4,443 | 1,050 |
| Output tokens a turn | 109 | 575 |
| Median session, s | 1805 | 926 |
| Sessions that run a test runner | 7 | 21 |
| Test runs | 413 | 141 |
| Sessions with a call cycle of 10 turns or more | 2 | 0 |
| Turns in those cycles | 470 | 0 |
| omp loop interrupts | 482 | 0 |
| Session wall, min | 780 | 359 |

(`session_stats.py <both runs> --instances`, `compare_cells.py`; both scored by the current
`score_local.py`. The other cell is `../flint-oQ8e-26inst-omp-bashonly-remap-sealed-2026-11-08/`.)

Four things differ between the two columns, so the pair does not say which one carries the result. The
three-instance smoke of `../flint-oQ8e-omp-thinking-64k-2026-12-14/` changed thinking alone (same tools,
same cap): none of three sessions ended on their own with it off, two did with it on. The Qwen4 cells
changed environments alone and their count did not move.

Resolved: `astropy-12907`, `astropy-14995`, `astropy-6938`, `django-10914`, `django-11001`, `django-11039`,
`pylint-5859`, `pytest-11143`, `pytest-11148`, `scikit-learn-10297`, `sphinx-10325`. That is each of the
ten that `../qwen36-omp-final-26inst-2026-11-12/` resolves and `sphinx-10325` (McNemar 1 against 0,
p = 1.0). Against Qwen4 on this harness (8/26): 4 against 1, p = 0.38. Against Inkling-2-Mini (12/26, the
instance whose session read the fix not counted): 2 against 3, p = 1.0. None of these separates two models
on 26 instances; the wall does: 372 min with setup against qwen36's 81.

## How a session spends its time

86 % of the characters the model writes are reasoning (1.98 M of 2.30 M; 604K output tokens in all, 575 a
turn against 109 with thinking off), and a session takes a quarter of the turns: 40 a session against 171.
No session repeats a call more than six times and omp's loop guard never fires. With thinking off the same
checkpoint drew 482 loop interrupts and `scikit-learn-10297` made one call 267 times.

Tool calls: `bash` 847 (197 `grep`, 125 `sed -n` windows, 89 `python`, 35 `git`), `read` 204, `edit` 111,
`write` 16, `grep` 15, `eval` 13, `todo` 10, `glob` 6.

- **`edit`: 62 of 111 calls rejected**, nearly all by omp's hashline format: 36 with no `[PATH#HASH]`
  header line above the body (the model sends the replacement text alone), 10 with no hunk header
  (`REM 60-66` where omp wants `CUT` or `PUT`). The model retries and every session that calls `edit`
  lands at least one. `sphinx-10325` has 11 rejected of 14 and five `write` calls beside them.
- **17 of 26 sessions were compacted** by omp at the 64K context, three of them twice.
- **Three replies ran into the 16,384-token output cap** (`astropy-12907`, `astropy-14365`,
  `django-11019`), the first two inside an `edit` call that repeats its `input` and `i` keys until the cap, the
  third in one reasoning block; omp cut two reasoning streams that repeated a short string
  (`django-11001`, `sphinx-10325`: "Thinking loop detected"). Each of those sessions went on.

## The five empty patches

- `django-11019`, `xarray-3364` and `sympy-11400` reach the cap on `bash` and `read` calls with no edit
  call in the session.
- `django-10924` ends on its own at 231 s with no edit: its last reply is "The filesystem scan is running
  in the background; I'll pick this up when it completes before making any edits."
- `seaborn-2848` ends at 693 s on a server error: its last accepted request is 56,746 tokens, and the
  next, after a `read` of `axisgrid.py`, is 66,518 against the 65,536 the server holds. omp had not
  compacted the session.

Five of the ten sessions at the cap carry a patch that does not resolve, two a patch that does
(`pytest-11148`, `sphinx-10325`). `requests-2148` and `pylint-6506` end at the cap with the package
broken: neither patch passes a single pass-to-pass test.

## Per instance

| Instance | End | Session s | Patch bytes | Verdict |
|---|:-:|--:|--:|---|
| `astropy__astropy-12907` | own | 886 | 504 | resolved |
| `astropy__astropy-14182` | cap | 1200 | 1,331 | fail-to-pass 0/1, pass-to-pass 9/9 |
| `astropy__astropy-14365` | own | 752 | 617 | fail-to-pass 0/1, pass-to-pass 8/8 |
| `astropy__astropy-14995` | own | 157 | 645 | resolved |
| `astropy__astropy-6938` | own | 850 | 573 | resolved |
| `astropy__astropy-7746` | own | 965 | 2,011 | fail-to-pass 0/1, pass-to-pass 56/56 |
| `django__django-10914` | own | 989 | 2,885 | resolved |
| `django__django-10924` | own | 231 | 0 | no patch |
| `django__django-11001` | own | 283 | 543 | resolved |
| `django__django-11019` | cap | 1200 | 0 | no patch |
| `django__django-11039` | own | 773 | 658 | resolved |
| `matplotlib__matplotlib-18869` | own | 1151 | 515 | fail-to-pass 0/4, pass-to-pass 3/3 |
| `mwaskom__seaborn-2848` | context | 693 | 0 | no patch |
| `pallets__flask-4045` | own | 284 | 978 | fail-to-pass 1/2, pass-to-pass 50/50 |
| `psf__requests-1963` | own | 812 | 430 | fail-to-pass 6/7, pass-to-pass 110/112 |
| `psf__requests-2148` | cap | 1200 | 2,108 | fail-to-pass 0/10, pass-to-pass 0/118 |
| `pydata__xarray-3364` | cap | 1200 | 0 | no patch |
| `pylint-dev__pylint-5859` | own | 415 | 650 | resolved |
| `pylint-dev__pylint-6506` | cap | 1200 | 1,149 | fail-to-pass 0/2, pass-to-pass 0/6 |
| `pytest-dev__pytest-11143` | own | 118 | 557 | resolved |
| `pytest-dev__pytest-11148` | cap | 1200 | 952 | resolved |
| `scikit-learn__scikit-learn-10297` | own | 190 | 1,551 | resolved |
| `sphinx-doc__sphinx-10325` | cap | 1200 | 5,158 | resolved |
| `sphinx-doc__sphinx-10451` | cap | 1200 | 1,140 | fail-to-pass 0/2, pass-to-pass 48/80 |
| `sympy__sympy-11400` | cap | 1200 | 0 | no patch |
| `sympy__sympy-11870` | cap | 1200 | 2,633 | fail-to-pass 0/1, pass-to-pass 58/58 |

Setup took 13 min on top of the sessions (756 s), so the cell's wall is 372 min.

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/flint-oQ8e-thinking-omp-26inst-2026-12-15`:
26 sessions under `localhost-only, no second copies`; no call returned content in the web, network,
history or copy class. 14 sessions tried the network and were refused, 12 ran a git history command (an
ancestor-only checkout shows nothing past the base commit), 3 reached for a second copy and were denied.

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl` (the current scorer), `sessions/`, `sandbox/` (the
profile each session ran under), `seal.txt`. The rollout log and the per-instance scaffold, environment
and scorer logs stay on the rig (`*.log` is not in git).
