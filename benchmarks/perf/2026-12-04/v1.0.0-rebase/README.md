# SGLang v1.0.0 rebase (`168f85b`)

The 68 patches replayed as commits on v0.5.23, then cherry-picked onto the v1.0.0 tag (3-way
merges), regenerated one `git diff` per commit. Env `sglang-100` (clone of the v0.5.23 env plus
`pip install -e ".[srt_mps]"`; MLX 0.32.4, mlx-lm `736ab0d`, mlx-vlm 0.6.5, transformers 5.19.0,
torch 2.13.0), with `sglang-100-inkling` and `sglang-100-qwen4` cloned from it.

## What changed in the patches

| Patch | Change |
|-------|--------|
| 002 | The `--kv-cache-dtype` aliases are gone: 1.0 validates the value against a fixed list, and `launch.sh` no longer passes the flag (inert on MLX). |
| 008 | `MlxAuxiliaryStateComponent` mirrors 1.0's `MambaComponent` attributes (grid from the tree slot, path cap and checkpoint level from the published config, upstream defaults when none is). |
| 014 | Imports moved with `utils/hf_transformers` to `hf_transformers`. |
| 018 | Admission eviction keys on `holds_state_slots` and evicts with `KVDemand(state_slots=…)`. |
| 019 | 1.0 ships `FlintConfig` and the `flint` reasoning and tool-call parsers (its GLM-4.7 detector now strips the call name); the patch keeps the MLX loader, window map, sinks and NoPE handling. |
| 023 | The KV-release hook is a deferred `kv_ops` entry for every finished request. |
| 045 | Inkling 2 configs register in `configs/all_configs.py` (1.0 dropped the package re-exports). |
| 050, 051, 054 | Merged around 1.0's MLX sampling warnings, test constructors and pool fields. |
| 077 | LoopCD's `ThinkingEntry` exposes `caches`, so the generic prefix snapshot carries it. |

Launcher: `--hybrid-cache-checkpoints-level 3` on every preset (1.0 defaults to fork-point and
request-end checkpoints, one state per path; the MLX auxiliary-state path is validated on one per
prefill chunk), `--tool-call-parser qwen` for the two presets that used the removed `qwen25`.

## Gates

`scripts/test_patch_gates.sh`: 68/68 apply on pristine v1.0.0, byte-identical live tree, 68/68
reject a second apply, 19/19 upstream model-free MLX unit-test files (1.0 names the suite
`extra-unit-test-mlx`). `import_smoke.py` 65/65. Every `scripts/eval/test_*_unit.py` passes in its
env (Inkling files in `sglang-100-inkling`, Qwen4 in `sglang-100-qwen4`).

## Basic evals (`gates_sweep.sh`, `gates.txt`)

Every preset whose weights are on disk, on its defaults, port 23340.

| Preset | validate | thinking | vision | video | codegen | defaults | sessions |
|--------|:--------:|:--------:|:------:|:-----:|:-------:|:--------:|:--------:|
| `qwen36` | 3/3 | VERIFIED | STRONG | STRONG | STRONG | STRONG | STRONG (0.75 s) |
| `qwen4` | 3/3 | VERIFIED | | | STRONG | STRONG | |
| `gemma4` | 3/3 | VERIFIED | STRONG | PARTIAL | STRONG | STRONG | STRONG (0.89 s) |
| `inkling2` | 3/3 | VERIFIED | | | STRONG | STRONG | |
| `nemotron-30b` | 3/3 | VERIFIED | | | STRONG | STRONG | |
| `flint` | 3/3 | VERIFIED | | | STRONG | STRONG | |
| `gemma4-31b` | 3/3 | VERIFIED | STRONG | STRONG | STRONG | STRONG | WEAK (49.8 s) |
| `qwen36-27b` | 3/3 | VERIFIED | STRONG | STRONG | STRONG | STRONG | STRONG (2.95 s) |
| `qwen36-27b` + Qwen3.8-27B | 3/3 | VERIFIED | STRONG | | STRONG | STRONG | |
| `qwen36-27b` + Qwopus3.8 (in-house) | 3/3 | VERIFIED | STRONG | | STRONG | STRONG | |

Not run: `coder-30b`, `qwen3-moe`, `qwen3-32b`, `qwen35`, `qwen35-9b-8bit`, `devstral` (weights not
on disk).

Open: `gemma4-31b` sessions, worst follow-up 49.8 s against 3.61 s on v0.5.23
(`benchmarks/perf/2026-11-30/pool-sizer/sessions-gate/`): in the third turn one of the four
conversations re-prefills its whole history while the other three hit. `gemma4` video answers
"down" for a circle moving right; no earlier video verdict exists for that preset.
