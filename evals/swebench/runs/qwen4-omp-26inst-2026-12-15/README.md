# qwen4, 26-instance sealed SWE-bench Lite cell on omp, thinking off: 23/26 non-empty, 6 at the cap, 20 sessions end on their own

The scorecard's 26 instances on the production preset `qwen4` (`mlx-community/Qwen4-35B-A3B-4bit`, MTP head
drafting): `PRESET=qwen4 MODEL_KEY=qwen4 TIMEOUT=900 INSTANCE_IDS="$(cat evals/swebench/scorecard_instances.txt)"
bash evals/swebench/smoke.sh`, omp 18.12.2, thinking off. The same command as `../qwen4-omp-26inst-2026-12-05/`
with three things changed underneath it:

- **the session's test environment exists.** Checkouts and venvs live in `~/.cache/m4-swebench/rollout/` and
  a damaged venv is rebuilt. The December 5 cell ran from `/tmp`, where the periodic cleaner had stripped the
  venvs: its log reports 5 of 26 environments and none of them was a venv any more.
- **the copy seal** (`sandbox.py`): a session cannot read a second copy of the code under test.
- **the server** is the patch series through 086 (Qwen4 step folds, 200 MB command buffer): 80 tok/s on a
  prompt mix where the December 5 build read 74.

## Result

| | December 5 | This cell |
|---|--:|--:|
| Test environments built (rollout log) | 5 | 18 |
| Non-empty patches | 21 | 23 |
| Sessions that end on their own | 15 | 20 |
| At the 900 s cap | 11 | 6 |
| Assistant turns | 3,184 | 2,370 |
| Output tokens a turn | 122 | 171 |
| Median session, s | 402 | 342 |
| Rollout wall, min | 226 | 191 |
| Sessions that run a test runner | 8 | 16 |
| Sessions with one call repeated 17 times or more | 7 | 5 |
| Resolved, the scorer at the time | 4 | 4 |
| Resolved, the current scorer | 7 | 9 |
| Sessions with a call cycle of 10 turns or more | 6 | 2 |
| Turns in those cycles | 871 | 147 |

(`python3 evals/swebench/session_stats.py <both runs> --instances`, `compare_cells.py`. A call cycle is a
stretch in which every turn's calls equal those one to four turns earlier.)

`score_local.py` as it was when the cell ran resolves **4/26**: `django-10914`, `django-11001`,
`django-11039`, `pylint-5859`. December 5 had `sphinx-10325` in place of `django-11001` (McNemar 1 against 1,
p = 1.0). That scorer could not build the environment of seven of this cell's patches (`install_fail`: five
`astropy`, `matplotlib-18869`, `scikit-learn-10297`), so its count is out of 19.

Scored again with the current scorer (`rescore/`: all 26 environments, issue #56) the cell resolves
**9/26**: the four above, `astropy-14995`, `astropy-6938` and `scikit-learn-10297`, whose environments now
build, and `pytest-11143` and `pytest-11148`, each held back before by one pass-to-pass test that fails on
this host with no patch applied. The December 5 cell scores 7/26 the same way: this cell has
`astropy-14995`, `astropy-6938` and `django-11001` where that one has `sphinx-10325` (McNemar 3 against 1,
p = 0.62).

Eight sessions ran on the no-environment prompt: the six `astropy`, `matplotlib-18869` and
`scikit-learn-10297`, whose installs failed on this host (BSD `sed` in the spec's `pre_install`, clang's
current default errors, Python 3.6 pins). `eval_env.py` builds all 26 after this cell;
`../qwen4-omp-allenvs-26inst-2026-12-15/` is the same command on that harness.

`sphinx-10451` does not apply anywhere: the session ran a sphinx build in the checkout and the captured
patch carries `.doctrees/environment.pickle` and `.doctrees/index.doctree` as `Binary files differ` stubs,
which `git apply` rejects along with the `typehints.py` change beside them. The capture leaves binary files
out after this cell (issue #57).

### What the sessions do

Tool calls: `bash` 1,101 (249 of them `sed -n` windows, 133 `python`), `eval` 387, `read` 355, `grep` 173,
`glob` 161, `edit` 113, `write` 63, `todo` 10. December 5: `bash` 2,461 with 1,167 `sed -n` windows, `eval` 24.
With an environment the model runs code in omp's `eval` tool (a Python cell: it imports the package and
inspects or calls it) where it read the same file window again and again without one.

The five sessions with a repeated call: `astropy-7746` (64), `astropy-14182` (42), `xarray-3364` (40),
`astropy-14365` (34), `sphinx-10325` (19). Three of the five are instances without an environment.

Four patches carry scratch files next to the fix: `django-10924` (`SOLUTION.md` and five test scripts),
`django-11019` (`widgets.py.bak`), `pylint-6506` (four test scripts), and `xarray-3364`, whose patch is
`fix_concat.py`, `test_missing_vars.py` and `concat.py.backup` with no change to `concat.py` itself.

### Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/qwen4-omp-26inst-2026-12-15`: 26
sessions, no call returned content in any class (7 sessions ran a history command, which shows nothing
past the base commit in an ancestor-only checkout; 1 tried the network and was refused).

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl` (the scorer as it was when the cell ran), `rescore/`
(the current scorer), `sessions/`, `sandbox/` (the profile each session ran under), `seal.txt`. The
rollout log and the per-instance scaffold, environment and scorer logs stay on the rig (`*.log` is not
in git).
