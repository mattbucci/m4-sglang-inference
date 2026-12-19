# Qwen4's MoE block on a decode row in two kernels (patch 090, issue #67)

Rapid-MLX's ablation (`../../2026-12-17/qwen4-rapid-mlx/`) put its affine-4 MoE path at 1.4 ms of a 10.8 ms
token. With patches 030 and 086, a decode row through mlx-lm's `SparseMoeBlock` is still some thirteen launches
and their reshapes:
- the float32 router;
- three gathered quantized matmuls and the SwiGLU for the eight routed experts;
- one folded matmul, a split, the SiLU, a multiply and the down matmul for the shared expert;
- the combine.

Patch 090 (`qwen4_moe_kernels.py`) keeps the router and patch 030's routing kernel and runs the rest in two
kernels, adapted from Rapid-MLX 1.1.9's affine-4 experts (MIT, David Dalcu):
- `experts_up`: the gate and up rows of all nine experts, their SwiGLU, and the shared expert's gate logit.
- `experts_down`: their down rows and patch 030's combine.

Each dot product follows MLX 0.32's `qmv_fast`. The router keeps mlx-lm's float32 matmul, but over a float32
copy of its bf16 weight made once. `SGLANG_MLX_QWEN4_MOE_KERNELS=1` is on in the `qwen4` preset, with patches
086, 088 and 089.

## Exactness

- **Unit test** (`scripts/eval/test_qwen4_moe_kernels_unit.py`, 14 checks): 16 decode rows at three input scales
  give patch 030's block (with 086's shared-expert fold) bit for bit, at Qwen4's widths with 64 experts.
- **Full model, teacher-forced** (`fidelity.py`, `fidelity.txt`):
  - 1,024 tokens of this repository's README are prefilled, then 512 decode steps are fed one at a time.
  - With the kernels, all 512 steps give the same logits as the preset without them, bit for bit.
- **Served**: every arm writes the same greedy text as its base.

## Raw MLX (`run.sh`; `mlx-community/Qwen4-35B-A3B-4bit`, 030, 086, 088 and 089 on, 200 MB command buffer)

| | Preset | + 090 |
|---|--:|--:|
| Primitives a step, 24-token prompt (`census-*.txt`) | 2,321 | 1,561 |
| Primitives a step, 8K prompt | 3,011 | 2,251 |
| Pipelined step, 8K, ms | 13.57 | 13.31 |
| Pipelined step, 24 tokens, ms (`host-split.jsonl`, preset / 090 / 090 / preset) | 11.98 / 12.21 | 11.49 / 11.47 |
| Building the graph in Python, ms | 2.98 / 3.17 | 2.50 / 2.50 |
| `mx.async_eval`, ms | 8.99 / 9.06 | 8.97 / 8.96 |

## The step is paced by the GPU, not the host

The first version (`first-version/`) still cast the router weight on every token, as mlx-lm does. It cut the
primitives to 1,601 and left the pipelined step where it was: preset 12.23 / 12.29 ms, kernels 12.18 / 12.17
(`first-version/host-split.jsonl`).

On the 40 MoE blocks alone (`moe_only.py`, `first-version/moe-only.jsonl`), it did what it was written for:

| 40 blocks, one row each | Build, ms | `mx.async_eval`, ms | GPU after the encode, ms |
|---|--:|--:|--:|
| 030 path | 0.80 | 3.0 | 1.3 |
| kernels | 0.44 | 0.84 | 3.3 to 3.4 |

So 2.5 ms of host work went away, and the step took the same time anyway.

A fixed host delay spun into every pipelined step (`variants.py --host-delay-ms`, `first-version/delay.jsonl`)
finds the bound:
- **The 030 path** absorbs 1.5 ms of delay at no cost and grows only past it.
- **The kernels** absorb 3 ms.

The step was paced by the GPU at about 12 ms, with the time spent waiting hidden inside `mx.async_eval`: a
near-zero wait for the previous token did not mean the host was the limit. The GPU-busy figure from `ioreg`
read 10 to 85 % on the same step and is no guide.

Other variants:
- `MLX_MAX_OPS_PER_BUFFER` at 50, 100, 200 and 400 (`first-version/ops-sweep.jsonl`) changed nothing.
- Binding each expert bank as its first expert, which counts fewer bytes toward the command-buffer limit,
  was no faster than binding it whole (`first-version/variants.jsonl`). The patch binds whole banks.

What did move the GPU was the router: `gate(x.astype(float32))` over a bf16 weight casts 1 MB to 2 MB, 40
times a token. Cast once, the kernels went from 12.03 to 11.48 ms against 11.97 / 12.22 for the preset
(`router-precast.jsonl`).

## Served (`decode_ab.py`, greedy, 256 tokens, display asleep; base, 090, 090, base)

| Prompt tokens | Without the draft, preset | + 090 | With the MTP head, preset | + 090 |
|--:|--:|--:|--:|--:|
| 479 | 12.21 / 12.35 ms | 11.90 / 11.88 | 9.42 / 9.33 | 9.08 / 9.17 |
| 3,799 | 13.49 / 13.51 | 13.14 / 13.11 | 10.30 / 10.27 | 10.04 / 10.27 |
| 7,583 | 13.61 / 13.59 | 13.24 / 13.19 | 11.73 / 11.52 | 11.56 / 11.58 |
| 30,391 | 14.29 / 14.26 | 13.81 / 13.80 | 11.66 / 11.61 | 11.60 / 11.58 |

Without the draft, the kernels are 0.3 to 0.5 ms a token faster at every depth (+2.6 to 3.5 %).

With the MTP head, they are +2 to 3 % at 479 tokens and within the A/A spread from 4K up. The kernels take
one-row steps, and the head's verify forwards (two to four rows) keep patch 030's block.

## The preset with 090 (`gates.sh`, `gates.txt`, `mix_plain.sh`, `after.out`)

Every served gate passes, and the log has no tracebacks and no kernel failures:

| Gate | Result |
|---|---|
| Capabilities | 3/3 |
| Thinking | VERIFIED |
| Codegen, defaults, sessions, vision, tool edit | STRONG |
| Penalties | PASS |
| Interleaved sessions | keep their code words |

There is no quality eval, since decode is bit-identical.

The six-prompt mix, decode tok/s:

| | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| MTP head (`mix-090.json`) | 74.0 | 89.7 | 73.8 | 93.1 | 82.7 |
| No draft (`mix-plain-090.json`) | 84.7 | 84.7 | 82.9 | 84.8 | 84.3 |

With patch 089 the same rows read 81.7 with the head and 80.8 without. The plain step gained more than the
head's, so prose now decodes 13 % slower with the head loaded than without it (issue #69), while code stays 6 to
10 % faster with it.

## Files

`run.sh`, `fidelity.py`, `fidelity.json`, `census-*.json`, `host-split.jsonl`, `<arm>.json`, `<arm>.out`,
`compare-*.md`, `variants.py`, `variants.sh`, `ops_sweep.sh`, `moe_only.py`, `router-precast.jsonl`,
`first-version/`, `gates.sh`, `gates.txt`, `mix_plain.sh`, `after.sh`, `after.out`, `mix-090.json`, `mix-plain-090.json`,
`tool-edit.json`, `penalties.json`, `interleaved.json`. Logs stay on the rig.
