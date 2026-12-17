# Cross-stack predictions exports

This directory holds deduplicated SWE-bench Lite prediction JSONL files
ready to ship to the 3090 stack for Docker-harness scoring.

The M4 box does not run the official SWE-bench Docker harness; the 3090
stack has the Docker setup and the score_docker.py harness. Every cell is
also scored here by `score_local.py`, which builds all 26 environments,
resolves all 26 of the dataset's own patches, and gives Docker's verdict on
50 of 52 instances of the two exports that have a Docker score (the two are
the requests instances of the `qwen4` export, whose tests call httpbin.org;
the local scorer serves its own). An export without a Docker score still has
a count that reads the same way. Local counts below are that scorer's, from
`../aggregate_bakeoff.py` (an instance whose session read the answer is not
counted). The handoff:

```
M4 (this box)                    3090 stack
─────────────                    ──────────
omp → SGLang+MLX rollouts
   ↓
aggregate.py --export
   ↓
predictions.jsonl    ────────►   score_docker.py --predictions <path>
                                    ↓
                                 scores-docker-summary.json  ──►  back to M4
                                 (this dir: qwen36-docker-summary.json)
```

## Files

- `{coder-30b,nemotron-30b,qwen3-moe,qwen38-27b}-omp-26inst-predictions.jsonl` — the same 26
  instances under omp (`runs/<cell>-26inst-omp-2026-11-13/`): 25, 10, 11 and 24 non-empty
  patches; local scorer 5, 1 and 11 of 26 for `coder-30b`, `qwen3-moe` and Qwen3.8-27B (the
  `nemotron-30b` cell is the all-environments export below).

- `qwopus38-coder-flash-omp-26inst-predictions.jsonl` — the same 26 instances on
  `mattbucci/Qwopus3.8-27B-Coder-Flash-MLX-4bit` under omp
  (`runs/qwopus38-coder-flash-26inst-omp-2026-11-30/`, 23/26 non-empty, local scorer 9/26,
  model name `sglang/qwopus38-coder-flash`).

- `qwen4-omp-26inst-predictions.jsonl` — the same 26 instances on the production preset `qwen4`
  under omp (`runs/qwen4-omp-26inst-2026-12-05/`, 21/26 non-empty, local scorer 9/26, model name
  `sglang/qwen4-omp`). **Docker 7/26 = 26.9 %** on the 3090 rig (`qwen4-omp-docker-summary.json`;
  7 resolved, 14 unresolved, 5 empty): the same seven, and the local scorer adds `requests-1963`
  and `requests-2148`, whose patches pass every fail-to-pass test against its own httpbin.

- `qwen4-omp-allenvs-26inst-predictions.jsonl` — the same command on the harness that builds every
  test environment (`runs/qwen4-omp-allenvs-26inst-2026-12-15/`, 19/26 non-empty, local scorer 10/26,
  model name `sglang/qwen4-omp-allenvs`). Its patches are diffs against the checkout after the
  spec's `pre_install`, the state the Docker test bed applies a patch to.
- `qwen4-thinking-omp-26inst-predictions.jsonl` — the same command with thinking on
  (`runs/qwen4-thinking-omp-26inst-2026-12-16/`, 18/26 non-empty, local 13/26, model name
  `sglang/qwen4-thinking-omp`).

- `inkling2-omp-26inst-predictions.jsonl` — the same 26 instances on Inkling-2-Mini under omp
  (`runs/inkling2-26inst-omp-2026-11-29/`, DSpark on, 1800 s cap): 19/26 non-empty, local scorer
  14/26, model name `sglang/inkling2`.

- `inkling2-omp-allenvs-26inst-predictions.jsonl` — the same command on the harness that builds every
  test environment (`runs/inkling2-omp-allenvs-26inst-2026-12-16/`, 22/26 non-empty, local scorer
  13/26, model name `sglang/inkling2-omp-allenvs`). Patches are diffs against the checkout after the
  spec's `pre_install`.

- `inkling2-loopcd-hidden-omp-26inst-predictions.jsonl` — the same 26 instances with LoopCD-Hidden
  (`runs/inkling2-loopcd-hidden-26inst-omp-2026-12-01/`, patch 074, strength 0.25): 20/26 non-empty,
  local scorer 13/26, model name `sglang/inkling2-loopcd-hidden`.

- `qwen36-p023-predictions.jsonl` — the same 26 instances rerun on
  SGLang v0.5.23 + patches 002–023 (`runs/qwen36-26inst-p023-2026-10-31/`):
  **26/26 non-empty patches**, local scorer 9/26 (its `pytest-11148` session read the upstream
  fix from git history and is not counted).

- `qwopus38-coder-flash-26inst-predictions.jsonl` — the same 26 instances on
  the Qwopus3.8-27B-Coder-Flash MLX 4-bit build through the sealed harness
  (`runs/qwopus38-27b-coder-flash-26inst-sealed-2026-11-02/`, 23/26 non-empty,
  local scorer 10/26, model name `sglang/qwopus38-27b-coder-flash`).
- `qwen38-27b-community-26inst-predictions.jsonl` — the same 26 instances on
  stock `mlx-community/Qwen3.8-27B-4bit` through the sealed harness
  (`runs/qwen38-27b-community-26inst-sealed-2026-11-02/`, 22/26 non-empty,
  local scorer 11/26, model name `sglang/qwen38-27b-community`).
- `qwen36-omp-26inst-predictions.jsonl` — the same 26 instances on qwen36
  through the omp scaffold and the sealed harness
  (`runs/qwen36-26inst-omp-2026-11-08/`, 26/26 non-empty, model name
  `sglang/qwen36-omp`); the opencode-vs-omp pair.
- `qwen36-omp-final-26inst-predictions.jsonl` — the same 26 instances on qwen36
  under omp with the fused-decode preset defaults (`runs/qwen36-omp-final-26inst-2026-11-12/`,
  26/26 non-empty, local scorer 12/26, model name `sglang/qwen36-omp-final`): the qwen36
  cell with five test environments.
- `qwen36-omp-allenvs-26inst-predictions.jsonl` — the same command on the harness that builds
  every test environment (`runs/qwen36-omp-allenvs-26inst-2026-12-16/`, 25/26 non-empty, local
  scorer 12/26, model name `sglang/qwen36-omp-allenvs`): the qwen36 cell of the README table.
  Patches are diffs against the checkout after the spec's `pre_install`.
- `qwen36-omp-replace-26inst-predictions.jsonl` — the same command with omp's edit tool in its
  replace format (`PI_EDIT_VARIANT=replace`, `runs/qwen36-omp-replace-26inst-2026-12-17/`, 25/26
  non-empty, local scorer 12/26, model name `sglang/qwen36-omp-replace`).
- `qwen36-omp-p033-26inst-predictions.jsonl` — the same 26 instances on qwen36
  under omp on the 25-patch tree (`runs/qwen36-26inst-omp-p033-2026-11-11/`,
  26/26 non-empty, model name `sglang/qwen36-omp-p033`); a second rollout of the omp cell.
- `flint-oQ8e-omp-26inst-predictions.jsonl` — the same 26 instances on Flint
  oQ8e, bash-only on omp through the sealed harness
  (`runs/flint-oQ8e-26inst-omp-bashonly-remap-sealed-2026-11-08/`, 5/26
  non-empty, 0/26 on the local scorer, model name `sglang/flint-oQ8e-omp`).
- `flint-oQ8e-thinking-omp-26inst-predictions.jsonl` — the same 26 instances on Flint oQ8e
  with thinking on, omp's full tool set and every test environment built
  (`runs/flint-oQ8e-thinking-omp-26inst-2026-12-15/`, 21/26 non-empty, local 12/26, model
  name `sglang/flint-oQ8e-thinking-omp`). Patches are diffs against the checkout after the
  spec's `pre_install`, as in the Qwen4 export on that harness.
- `flint-int4-thinking-omp-26inst-predictions.jsonl` — the same command on the vendor's 4-bit
  checkpoint (`runs/flint-int4-thinking-omp-26inst-2026-12-16/`, 19/26 non-empty, local 12/26,
  model name `sglang/flint-int4-thinking-omp`).
- `qwen36-predictions.jsonl` — deduplicated qwen36 results across all
  archived runs in `evals/swebench/runs/`. **26 instances, 21 non-empty
  patches (80.8%)** (export at commit a5a52d8). The 5 empty:
  `django__django-11019`, `pallets__flask-4045`, `psf__requests-2148`,
  `sphinx-doc__sphinx-10451`, `sympy__sympy-11870`.
- `qwen36-docker-summary.json` — the official Docker verdict from the
  3090 rig (2026-07-19; see Results below).
- `nemotron-30b-intent-last-omp-26inst-predictions.jsonl` — nemotron-30b under omp with the intent
  field last (`runs/nemotron-30b-intent-last-omp-26inst-2026-12-06/`, 16/26 non-empty, local 3/26).
- `nemotron-30b-omp-allenvs-26inst-predictions.jsonl` — the same command on the harness that builds
  every test environment (`runs/nemotron-30b-omp-allenvs-26inst-2026-12-15/`, 18/26 non-empty, local
  3/26, model name `sglang/nemotron-30b-omp-allenvs`). Patches are diffs against the checkout after
  the spec's `pre_install`, as in the Qwen4 export on that harness.

## Regenerate

```bash
python evals/swebench/aggregate.py \
    --export evals/swebench/exports/qwen36-predictions.jsonl \
    --model-filter sglang/qwen36
```

The aggregator prefers records with non-empty patches when deduplicating
across runs that hit the same instance multiple times — without that, the
alphabetic last-write-wins would prefer 0-byte diagnostic runs (e.g.
`qwen36-thinking-*`) over real post-proxy runs.

## Score on the 3090

```bash
# On the 3090 stack — the predictions file must live in a DEDICATED subdir:
# score_docker.py derives run_id from the parent dir name and writes
# scores-docker/ + scores-docker-summary.json next to the file.
# (There is no --output flag.)
mkdir -p evals/swebench/m4-imports/qwen36-m4
cp <m4-export> evals/swebench/m4-imports/qwen36-m4/predictions.jsonl
python evals/swebench/score_docker.py \
    --predictions evals/swebench/m4-imports/qwen36-m4/predictions.jsonl \
    --max-workers 1 --timeout 1800
```

## Results (scored 2026-07-19 on the 3090 rig)

**Official Docker rate: 9/26 resolved = 34.6%** (9/21 = 42.9% of non-empty;
12 unresolved, 5 empty, **0 errors** — all 21 non-empty patches ran, including
the 8 old-Python instances M4 cannot build).

- **All 5 M4-local resolves re-resolved under Docker** (no flips —
  `score_local.py` was accurate on its subset): django-10914, django-11001,
  django-11039, pylint-5859, sphinx-10325.
- **4 additional resolves came from the M4-untestable class**:
  astropy-12907, astropy-14995, pytest-11143, scikit-learn-10297.
- Against the pre-registered expectation band ("60-80% strong, >50% confirms
  the qwen36 recommendation"): **34.6% lands below the confirmation bar.**
  The number is consistent with the ~30B-class SWE-bench Lite band; the
  earlier 93.75%/80.8% patch-engagement figures measured plausibility, not
  correctness. qwen36 remains the only model that completes the agentic loop
  on M4 — the recommendation stands on that basis, with pass-rate expectations
  now calibrated by an official harness number.

Receipts on the 3090 rig: `evals/swebench/m4-imports/qwen36-m4/`
(predictions copy, `scores-docker-summary.json`, archived official report).

The current `score_local.py` scores this export 9/26 with the same verdict
as Docker on all 26 instances (`qwen36-local/`).

**Provenance.** This export is deduplicated qwen36 sessions from before the
harness was sealed (network open, checkouts with every branch, second copies
readable). Six of its nine resolving patches come from runs whose session
logs were not kept, so those sessions cannot be audited: `astropy-14995`,
`django-10914`, `django-11001`, `django-11039`, `pylint-5859`,
`sphinx-10325`. The other three (`astropy-12907`, `pytest-11143`,
`scikit-learn-10297`) were written again byte for byte by audited sessions.
The sealed qwen36 cells resolve 12/26 and 10/26 (omp, two cells with every
test environment), 12/26 (omp, with five) and 9/26 (opencode) on the local
scorer.
