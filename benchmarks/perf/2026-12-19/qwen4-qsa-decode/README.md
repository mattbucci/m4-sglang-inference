# Qwen4's sparse attention on a decode row in four kernels (patch 091, issue #67)

Past its 2,048-token budget, Qwen4's attention picks 512 blocks of four keys a token: the indexer scores every
compressed block and keeps the best, and the attention reads only those keys. On a decode row mlx-lm does this
in about forty launches a layer:
- the strided block keys cast to float32, the float32 matmul against the four indexer heads, ReLU, the head
  sum and the scale;
- `argpartition`, which is a full sort on the GPU;
- the picked blocks' positions with the query's own partial block, and the mask;
- a gather of those rows from the KV cache into new arrays, then SDPA.

Patch 091 (`qwen4_qsa_kernels.py`) does it in four kernels, all of them bit-identical to mlx-lm:

| Kernel | What it does | Why it matches mlx-lm |
|---|---|---|
| `qsa_scores` | The matmul, reading the bf16 block keys in place, then ReLU, head sum and scale | MLX runs this matmul as a GEMM over 8x8 simdgroup tiles; the kernel does the same MMAs in the same key order. The head sum is sequential, as MLX reduces it |
| `qsa_select` | One threadgroup: a radix select for the 512th score, the blocks above it and the lowest-indexed ties, a bitonic sort, then positions and mask | On the GPU `argpartition` returns a stable sort's prefix (54 of 54 probes, ties included), so the sort orders by score down, then index up |
| `qsa_sdpa` (two passes) | MLX's two-pass vector SDPA (`sdpa_vector_2pass_1` / `_2`), loading each key and value row through the selection | MLX uses 128 blocks for 2,052 keys. The first decode row also runs the gather and MLX's SDPA, and keeps the in-place path only if the two agree bit for bit |

`SGLANG_MLX_QWEN4_QSA_KERNELS=1`; on in the `qwen4` preset with patches 086 and 088 to 090. It covers decode rows
only (batch one, one row, no left padding, text positions); everything else takes mlx-lm's path.

## Where the time was (`knockout.py`, `knockout.jsonl`)

Pipelined step in raw MLX, ms. In the knock-out arms the selection made at the first decode step is reused
(the indexer cache is still written), and the attention reads a contiguous slice instead of gathering. These
arms are not correct forwards; they bound what fusing each part can return.

| Context | Preset | Selection reused | And no gather |
|--:|--:|--:|--:|
| 8K | 13.18 / 13.23 | 12.31 | 11.89 |
| 30K | 13.64 / 13.71 | 12.29 | 11.95 |

The selection cost 0.9 ms of a GPU-paced step at 8K and 1.4 ms at 30K, and the gather another 0.3 to 0.4 ms.
Its arithmetic is a few thousand dot products of width 128, so this cost was almost all launches and float32
copies.

## Exactness

- **Unit test** (`scripts/eval/test_qwen4_qsa_kernels_unit.py`, 22 checks):
  - The selection matches mlx-lm's on synthetic indexer caches of 2,049 to 65,536 tokens, with and without
    tied scores: positions, order and mask.
  - After stock prefills of 2,100, 3,000 and 9,000 tokens, decode steps give the stock attention output bit
    for bit. Every step ran the kernels.
- **Full model, teacher-forced** (`fidelity.py`, `fidelity.txt`): 4,096 tokens of this repository's docs were
  prefilled, then 512 decode steps were fed one at a time. All 512 steps give the same logits as the preset
  without the patch, bit for bit.
- **Served**: every arm writes the same greedy text as its base.

## Raw MLX (`run.sh`; `mlx-community/Qwen4-35B-A3B-4bit`, 030, 086 and 088 to 090 on, 200 MB command buffer)

| | Preset | + 091 |
|---|--:|--:|
| Primitives a step past the budget (`census-*.txt`) | 2,251 | 1,671 |
| Pipelined step, 8K, ms (census) | 13.26 | 12.67 |
| Pipelined step, 30K, ms (census) | 13.46 | 12.79 |
| Pipelined step, 8K, ms (`host-split.jsonl`, preset / 091 / 091 / preset) | 13.26 / 13.26 | 12.65 / 12.68 |

## Served (`decode_ab.py`, greedy, 256 tokens, display asleep; base, 091, 091, base)

| Prompt tokens | Without the draft, preset | + 091 | With the MTP head, preset | + 091 |
|--:|--:|--:|--:|--:|
| 479 (under the budget) | 11.92 / 11.89 ms | 11.90 / 11.62 | 9.11 / 9.37 | 9.40 / 9.06 |
| 3,799 | 13.14 / 13.12 | 12.74 / 12.72 | 10.31 / 10.25 | 10.31 / 10.11 |
| 7,583 | 13.20 / 13.04 | 12.48 / 12.78 | 11.59 / 11.57 | 11.21 / 11.15 |
| 30,391 | 13.63 / 13.85 | 12.95 / 12.92 | 11.66 / 11.55 | 11.45 / 11.54 |

**Without the draft:** past the budget the step is 0.4 to 0.8 ms a token faster (+3 % at 4K, +2 to 6 % at 8K,
+6 % at 30K), and it is nearly flat with depth: 12.7 ms at 4K, 12.9 at 30K.

**With the MTP head:** +3.5 % at 8K and within noise elsewhere. The head's verify forwards are several rows
and keep mlx-lm's path.

The first version (`first-version/`) fused only the selection and kept the gather and MLX's SDPA. It
served +0.8 % at 4K, +0.9 % at 8K and +4.4 % at 30K. Moving the reads into the attention made up the
difference.

## The preset with 091 (`gates.sh`, `gates.txt`, `mix_plain.sh`, `run.out`)

The gates were run on the preset with the variable set, and every served gate passes; the log has no
tracebacks and no kernel failures:

| Gate | Result |
|---|---|
| Capabilities | 3/3 |
| Thinking | VERIFIED |
| Codegen, defaults, sessions, vision, tool edit | STRONG |
| Penalties | PASS |
| Interleaved sessions | keep their code words |

There is no quality eval, since decode is bit-identical. The six-prompt mix's prompts sit under the budget, so
it does not move: 81.3 tok/s with the MTP head (`mix-091.json`) and 84.3 without (`mix-plain-091.json`).

## The tripwire (`tripwire_ab.sh`, `tripwire/`)

The fleet tripwire's recipe has the MTP head on, random-token prompts and 64 tokens. Re-armed with 091, it read
81.8 / 70.0 / 66.3 tok/s at 1K / 8K / 32K (`benchmarks/baselines.json`). Run off, on, on, off, the same
instrument reads:

| | 1K | 8K | 32K |
|---|--:|--:|--:|
| Without 091 | 84.2 / 83.3 | 73.4 / 72.0 | 66.4 / 66.8 |
| With 091 | 79.4 / 85.3 | 74.6 / 73.1 | 66.6 / 67.5 |

The instrument moves 3 to 4 % between runs, and with the head on 091 is neutral within that.

## Files

`run.sh`, `knockout.py`, `knockout.sh`, `knockout.jsonl`, `fidelity.py`, `fidelity.json`, `census-*.json`,
`host-split.jsonl`, `<arm>.json`, `<arm>.out`, `compare-*.md`, `first-version/`, `gates.sh`, `gates.txt`,
`mix_plain.sh`, `mix-091.json`, `mix-plain-091.json`, `tool-edit.json`, `penalties.json`, `interleaved.json`,
`tripwire_ab.sh`, `tripwire_ab.out`, `tripwire/`.
Logs stay on the rig.
