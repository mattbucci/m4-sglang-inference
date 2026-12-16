# The dataset's own patches on the local scorer: 26/26 resolved, 23/26 before two host fixes

`python evals/swebench/score_local.py --gold --out evals/swebench/runs/gold-26inst-2026-12-15/scores.jsonl`:
the scorecard's 26 instances with `model_patch` set to the dataset's `patch`. A patch that is right by
definition tells what the scorer and this host add to a verdict: an instance it does not resolve cannot be
resolved by a session's patch either.

## Result

| | Before the fixes | Now |
|---|--:|--:|
| Resolved | 23 | **26** |
| Scoring time, min | 19 | 19 |

| Instance | Before | Now | Cause |
|---|---|---|---|
| `psf__requests-1963` | fail-to-pass 6/7, pass-to-pass 110/112 | resolved | `test_POSTBIN_GET_POST_FILES_WITH_DATA`: HTTP 429 from httpbin.org |
| `psf__requests-2148` | fail-to-pass 9/10, pass-to-pass 118/118 | resolved | `test_auth_is_stripped_on_redirect_off_host`: no redirect back from httpbin.org |
| `pylint-dev__pylint-6506` | fail-to-pass 0/2, pass-to-pass 0/6 | resolved | every test ends in `UnknownMessageError: c-extension-no-member` |

- **requests.** The test suite goes to httpbin.org unless `HTTPBIN_URL` names another server, and the
  public service rate-limits a test run from this host. The same two tests failed in the score log of
  every cell, whatever the patch. The scorer now starts an httpbin on a loopback port for a requests
  instance (`eval_env.LocalHttpbin`, `httpbin==0.10.4` under gunicorn); the 121 tests of `requests-1963`
  take 0.8 s against it where they took 17 s.
- **pylint.** The checkout has no `pyproject.toml`. The pip of the Docker images installed such a project
  with `setup.py develop`, which puts the checkout on `sys.path`; pip 26 builds an editable wheel and
  setuptools serves a flat layout through an import hook with no path entry. pylint maps each checker
  file to a module through `sys.path`, so none registered under `pytest -rA` (under `python -m pytest`
  the working directory is on the path, which hid it). `eval_env.install_env` now sets
  `PIP_CONFIG_SETTINGS=editable_mode=compat` for such a checkout.

Five pass-to-pass tests fail on this host with no patch applied and are not charged (`p2p_host_failing`
on the row): `test_pyopenssl_redirect` and `test_stream_timeout` (`requests-1963`),
`test_mixed_case_scheme_acceptable` (`requests-2148`, an HTTPS request a loopback httpbin does not
serve), and one each in `pytest-11143` and `pytest-11148`.

## What it changed in the cells

The three instances were scored again in every bake-off cell (`aggregate_bakeoff.py`; the rows as they
were are in `scores.before-host-fixes.jsonl` beside each score file). No cell resolves `pylint-6506`.

| Cell | Before | Now | Gained |
|---|--:|--:|---|
| qwen36, omp, test environments | 9 | 10 | `requests-2148` |
| qwen36, omp | 10 | 12 | both requests instances |
| qwen36, opencode | 8 | 9 | `requests-2148` |
| Inkling-2-Mini, omp | 12 | 14 | both |
| Inkling-2-Mini + LoopCD, omp | 10 | 12 | both |
| Inkling-2-Mini + LoopCD-Hidden, omp | 12 | 13 | `requests-1963` (`requests-2148` resolves too, from a session that read the installed requests: not counted) |
| Flint oQ8e, thinking on, test environments | 11 | 12 | `requests-1963` |
| Qwen3.8-27B, omp | 9 | 11 | both |
| Qwen3.8-27B, opencode | 9 | 11 | both |
| Qwopus3.8-27B-Coder-Flash, omp | 8 | 9 | `requests-1963` |
| Qwopus3.8-27B-Coder-Flash, opencode | 8 | 10 | both |
| Qwen4, omp, test environments | 8 | 10 | both |
| Qwen4, omp | 7 | 9 | both |
| coder-30b, omp | 4 | 5 | `requests-1963` |
| nemotron-30b, omp, test environments | 2 | 3 | `requests-1963` |

`qwen3-moe` (1), the Flint bash-only cell (0) and the Docker-scored qwen36 export (9) do not move.

**Against Docker.** `aggregate_bakeoff.py --docker`: the local verdict equals Docker's on 50 of the 52
instances the 3090 rig scored. The two that differ are `requests-1963` and `requests-2148` of the Qwen4
export, unresolved in Docker and resolved here. Both patches pass every fail-to-pass test against the
local httpbin. Whether the Docker run met httpbin.org's rate limit is a question for that rig: its
harness scores the same tests against the public service.

## Files

`scores.jsonl` (the 26 rows now), `scores-before-fixes.jsonl` (the first run). The scorer's logs stay on
the rig (`*.log` is not in git).
