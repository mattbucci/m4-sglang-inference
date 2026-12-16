# qwen36 on the six instances the harness fixes change: no version error, the requests and pylint suites run, 4/6 resolved

`PRESET=qwen36 TIMEOUT=900 INSTANCE_IDS="pytest-11143 pytest-11148 requests-1963 requests-2148 pylint-6506
matplotlib-18869" bash evals/swebench/smoke.sh`, omp 18.12.2, thinking off, patch series through 087. The
command of `../qwen36-omp-allenvs-26inst-2026-12-15/` on the instances whose sessions three harness fixes
reach:

- the sealed checkout keeps the tags on the base commit's history (issue #63): pytest and matplotlib
  install under their real version;
- a requests session gets `HTTPBIN_URL` for an httpbin on loopback (issue #64);
- a checkout with no `pyproject.toml` is installed as a path entry (issue #64): pylint registers its
  checkers under `pytest`.

One session an instance, so a verdict that moves is one sample. What the fixes are for is in the
transcripts, and that is not a sample.

## What the sessions saw

Counted over the tool results of each session, December 15 against this run:

| Instance | In the results | December 15 | This run |
|---|---|--:|--:|
| `pytest-11143` | `requires pytest-2.0, actual pytest-0.1.dev…` | 2 | 0 |
| `pytest-11148` | the same | 2 | 0 |
| `pytest-11148` | results naming a placeholder version (`0.1.dev…`) | 17 | 0 |
| `requests-1963` | most tests passed in one run | 0 | 20 |
| `requests-2148` | most tests passed in one run | 1 | 40 |
| `pylint-6506` | `UnknownMessageError` | 1 | 0 |
| `pylint-6506` | most tests passed in one run | 8 | 67 |
| `matplotlib-18869` | results naming the real version (`3.4.2.post1324`) | 0 | 2 |

`pytest-11148` no longer touches `pyproject.toml`: on December 15 it deleted the `minversion` line twice
and ended at the cap with that edit in its patch.

## Verdicts

| Instance | December 15 | s | This run | s |
|---|---|--:|---|--:|
| `matplotlib__matplotlib-18869` | fail-to-pass 0/4 | 96 | fail-to-pass 0/4 | 58 |
| `psf__requests-1963` | fail-to-pass 6/7 | 43 | resolved | 104 |
| `psf__requests-2148` | resolved | 91 | resolved | 108 |
| `pylint-dev__pylint-6506` | fail-to-pass 0/2 | 92 | fail-to-pass 0/2 | 102 |
| `pytest-dev__pytest-11143` | resolved | 71 | resolved | 61 |
| `pytest-dev__pytest-11148` | fail-to-pass 0/2, at the cap | 900 | resolved | 495 |

(Both columns from the scorer with its own httpbin and the path-entry install.) Six of six patches, every
session ends on its own, five run a test runner (54 runs).

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/qwen36-omp-hostfix-6inst-2026-12-16`:
six sessions under `localhost-only, no second copies`, no call returned content in any class. The
`pytest-11148` session ran nine git history commands (`git log --all`, `--grep`, `git show`): the newest
commit any of them shows is the instance's base commit, with the tags now in the checkout.

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/`, `seal.txt`.
