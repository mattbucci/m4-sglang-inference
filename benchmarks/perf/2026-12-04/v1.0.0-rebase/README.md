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
| `gemma4-31b` | 3/3 | VERIFIED | STRONG | STRONG | STRONG | STRONG | STRONG (3.79 s, after 018 below) |
| `qwen36-27b` | 3/3 | VERIFIED | STRONG | STRONG | STRONG | STRONG | STRONG (2.95 s) |
| `qwen36-27b` + Qwen3.8-27B | 3/3 | VERIFIED | STRONG | | STRONG | STRONG | |
| `qwen36-27b` + Qwopus3.8 (in-house) | 3/3 | VERIFIED | STRONG | | STRONG | STRONG | |

Not run: `coder-30b`, `qwen3-moe`, `qwen3-32b`, `qwen35`, `qwen35-9b-8bit`, `devstral` (weights not
on disk).

`gemma4` video reads PARTIAL on v0.5.23 too (two runs on the old tree, `components/sglang-v0.5.23`
via `PYTHONPATH`): the 26B model answers "down" for a circle moving right; the stack is not involved.

## Patch 018 after the first sweep (`slots_check.sh`, `slots.txt`)

The first sweep read `gemma4-31b` sessions WEAK: worst follow-up 49.8 s against 3.61 s on v0.5.23
(`benchmarks/perf/2026-11-30/pool-sizer/sessions-gate/`). Logged admission showed why: the pre-pass
reserved the pool sizer's four slots per admitted request, so three follow-ups admitted together
asked for 12 of the 16 slots with none free and evicted 8 cached states; on 1.0 that took one
conversation's whole path, and its next turn re-prefilled 4.6K tokens. A request takes at most two
slots before its first forward (a working slot unless it holds one, a chunk-tracking slot unless it
holds one), and 018 now reserves those.

| Preset | Sessions (worst follow-up) | Distinct requests, 3x the slots, at full concurrency | Server errors |
|--------|---------------------------:|------------------------------------------------------:|--------------:|
| `gemma4-31b` | STRONG (3.79 s) | 48 of 48 finished (16 slots) | 0 |
| `gemma4` | STRONG (0.85 s) | 96 of 96 (32) | 0 |
| `qwen36` | STRONG (0.68 s) | 192 of 192 (64) | 0 |
| `qwen36-27b` | STRONG (2.86 s) | 192 of 192 (64) | 0 |
| `nemotron-30b` | STRONG (0.95 s) | 192 of 192 (64) | 0 |
| `flint` | STRONG (0.74 s) | 192 of 192 (64) | 0 |

## Decode tripwire against the v0.5.23 baselines (`tripwire.sh`, `tripwire.txt`)

`bench_regression.sh` live compare, tripwire recipe (`CTX=36000 MEM_FRAC=0.45`, radix off), 64 output
tokens, one run per depth; a drop over 10 % at any depth fails.

| Preset | 1K | 8K | 32K | Against the baseline |
|--------|---:|---:|----:|----------------------|
| `qwen36` | 100.1 | 80.9 | 65.3 | +0.5 / +0.5 / +0.3 %, recall 6/6 at 28K |
| `qwen4` | 55.5 | 47.6 | 45.5 | +4.5 / +3.3 / +4.4 % |
| `gemma4` | 74.9 | 62.0 | 48.6 | +8.1 / -4.2 / -7.4 % |
| `inkling2` | 47.1 | 55.9 | 41.5 | -9.2 / +0.5 / -2.8 % |
| `gemma4-31b` | 22.4 | 18.7 | 19.0 | baseline taken without its draft |
| `qwen36-27b` | 28.0 | 27.5 | 21.0 | baseline taken without its draft |
| `nemotron-30b` | 88.7 | 78.2 | 69.5 | no baseline armed |
| `flint` | 67.8 | 60.1 | 45.0 | no baseline armed |

The first `qwen36` and `qwen36-27b` runs served a 470-token pool and refused every request: the
launcher passed the 64-slot radix checkpoint budget with the radix cache off, and the pool sizer
(patch 054) reserved 4 GB of snapshots that cannot exist there. `launch.sh` now passes the budget
only with the radix cache on; the 256K recipe (radix off) gets that memory back too.

## Old against new, mirrored (`stack_ab.sh`, `ab-*.json`)

Greedy `decode_ab.py`, 256 tokens, two runs per arm, order v0.5.23 / v1.0.0 / v1.0.0 / v0.5.23 (the old
arm is `components/sglang-v0.5.23` on `PYTHONPATH` with the pre-rebase launcher).

| Preset | Prompt | v0.5.23 | v1.0.0 |
|--------|-------:|--------:|-------:|
| `inkling2` | 958 / 7,625 / 26,067 | 64.5 / 62.6 / 51.9 tok/s | 65.0 / 62.6 / 51.9 |
| `gemma4` | 957 / 7,599 / 25,976 | 79.9 / 61.4 / 56.0 | 76.9 / 63.3 / 57.9 (77.8 / 63.6 / 58.3 after 079) |

`inkling2` is unchanged, so its tripwire -9.2 % at 1K was a single short run. `gemma4`'s raw
completion prompts carry one more token on v1.0.0 (the BOS 1.0's Gemma tokenizer adds, correct for a
raw prompt), so the two stacks decode different text with the draft on and its acceptance moves with it.

## Patch 079: one BOS on Gemma chat prompts

Comparing those prompts turned up the chat side of the same change: every `gemma4` chat request
started `[2, 2, ...]` on v1.0.0 (17 prompt tokens against 16 on v0.5.23). 1.0 restores Gemma's
`add_bos_token`, and a multimodal server hands the engine the rendered prompt as text, which the
engine's encode prefixed with a BOS ahead of the template's own. Patch 079 drops the template's
leading BOS from that text when the tokenizer adds one itself; text and image requests on `gemma4`
then start with one BOS. After it (`gates.txt`): `gemma4` and `gemma4-31b` pass every eval again
(validate 3/3, thinking VERIFIED, vision STRONG, codegen and defaults STRONG, sessions 0.87 s and
3.56 s; `gemma4-31b` video STRONG), and `qwen36`, whose tokenizer adds no BOS, is unchanged.
