# SGLang v1.0.1 cutover: the patch stack rebased and squashed to nine files

The stack moved from `v1.0.0` (`168f85b`) + 87 patches to `v1.0.1` (`48602b7`) + 9 patch files. The 86
surviving changes were rebased one by one, then folded in contiguous runs; the squashed tree is
byte-identical to the unsquashed rebase. Envs: `sglang-101`, `sglang-101-qwen4`, `sglang-101-inkling`
(clones of the 1.0.0 envs plus `meteorjson`, `xgrammar 0.2.9`, `sgl-deepseek-recipe 0.2.3`, `fastokens`,
`httpx`, `tml-renderers 0.4.2`; MLX 0.32.4 and the mlx-lm pins unchanged).

## What upstream took over, and what it broke on MLX

| Upstream v1.0.1 | Effect here |
|---|---|
| Ships the Inkling 2 config, tool parser and a CUDA processor | Change 045 keeps only its MLX runner part. The MLX image processor moved to `processors/inkling2_mlx.py` and both register by backend |
| Renders Inkling 2 chats with its own encoder (`tml-renderers`) | The encoder omits the image token the MLX processor expands (HTTP 400 on images). On MLX Inkling 2 keeps its chat template |
| Reads `qwen4_moe` as Qwen4-Exp and applies CUDA overrides (64-token pages, KV dtypes) | The server crashed on its first request (`alloc_extend is only for paged allocator`). The overrides are skipped on MLX |
| Words context overflow with OpenAI's sentence | Change 087 dropped |
| Sizes sampling rows from Inkling 2's padded vocabulary (201,024 over a 200,058-wide head) | The scheduler crashed on a penalized request. Rows are cut to the head's width |
| Reworked penalties (`sampling/penalties.py`), `sampling_info.facts`, `Req` in `managers/req.py` | Imports and one test reference ported |
| `test_metal_profiler.py` reads an unpublished device config | Fails on the pristine tag; fixed in the patch that carries upstream test fixes |

## Checks

- **Patch gates** (`scripts/test_patch_gates.sh`): 9 of 9 apply on pristine v1.0.1, the live tree is
  byte-identical, none applies twice, 19 of 19 upstream MLX unit test files pass.
- **Import smoke:** 74 of 74 patched modules.
- **Unit suites:** main env 49 passed, 14 skipped; the Qwen4 tests in the Qwen4 env 9 of 9; the Inkling
  and draft tests in the Inkling env 10 of 10.
- **Served gates** (`gates.sh <preset>`, `gates-<preset>.txt`):

| Preset | Result |
|---|---|
| `qwen4` | validator 3/3, thinking VERIFIED, codegen / defaults / sessions / vision / tool edit STRONG, penalties PASS, interleaved sessions keep their code words |
| `qwen36` | the same, and video STRONG |
| `inkling2` | validator 3/3, thinking VERIFIED, defaults / sessions / vision STRONG, interleaved ok; tool edit PARTIAL and the penalties probe FAIL (its 160 tokens go to thinking, so it reads no content). Neither was gated on this preset before |

- **Probe sweep** (`scripts/eval/probe_all.sh`): flint, gemma4-31b, qwen36-27b, nemotron-30b, coder-30b,
  qwen3-moe and qwen3-32b pass every probe; gemma4 passes all but video (PARTIAL in three runs, with no
  earlier verdict on record). qwen35, qwen35-9b-8bit and devstral were not probed: their checkpoints are
  not in the cache.
- **Decode tripwires** (`benchmarks/regression/`): qwen4 89.7 / 75.2 / 70.1 tok/s at 1K / 8K / 32K
  (81.9 / 75.1 / 67.1 before change 097 and the cutover), qwen36 99.0 / 81.0 / 64.2 (98.5 / 80.8 / 64.5).

## Files

`gates.sh`, `gates-<preset>.txt`, `<preset>-tool-edit.json`, `<preset>-penalties.json`,
`<preset>-interleaved.json`. Logs stay on the rig.
