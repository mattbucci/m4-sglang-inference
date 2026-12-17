# Qwen4's GatedDeltaNet on a decode row in one kernel (patch 089, issue #67)

Rapid-MLX's ablation (`../qwen4-rapid-mlx/`) put its fused GatedDeltaNet decode at 0.6 ms of a 10.8 ms token,
bit-exact against its own composed path. mlx-lm's `GatedDeltaNet` on one token is some twenty-five launches
between the input projections and the output projection. Patch 089 runs them as one kernel a value head
(`qwen4_gdn_kernels.py`), adapted from Rapid-MLX 1.1.9's to mlx-lm's arithmetic.
`SGLANG_MLX_QWEN4_GDN_KERNEL=1`, on in the `qwen4` preset with patches 086 and 088.

## Exactness

- **Unit test** (`scripts/eval/test_qwen4_gdn_kernels_unit.py`, 11 checks): after a stock prefill, eight
  decode steps give the stock forward's output, conv window and recurrent state bit for bit, with plain and
  4-bit projections.
- **Full model, teacher-forced** (`fidelity.py`, `fidelity.txt`): 1,024 tokens of this repository's README
  prefilled, then 512 decode steps fed one at a time. With the kernel, 512 of 512 steps give the same logits
  as the preset without it, bit for bit.
- **Served**: every arm writes the same greedy text as its base.

## Raw MLX (`run.sh`; `mlx-community/Qwen4-35B-A3B-4bit`, 086 and 088 on, 200 MB command buffer)

| | Preset | + 089 |
|---|--:|--:|
| Primitives a step, 24-token prompt (`census-*.txt`) | 3,071 | 2,321 |
| Primitives a step, 8K prompt | 3,761 | 3,011 |
| Pipelined step, 8K, ms | 14.69 | 13.78 |
| Pipelined step, 24 tokens, ms (`host-split.jsonl`, preset / 089 / 089 / preset) | 12.65 / 12.67 | 12.21 / 11.98 |
| `mx.async_eval`, ms | 9.51 / 9.59 | 9.09 / 9.04 |

## Served (`decode_ab.py`, greedy, 256 tokens, display asleep; base, 089, 089, base)

| Prompt tokens | Without the draft, preset | + 089 | With the MTP head, preset | + 089 |
|--:|--:|--:|--:|--:|
| 479 | 12.56 / 12.73 ms | 12.32 / 12.12 | 9.40 / 9.36 | 9.20 / 9.11 |
| 3,799 | 13.84 / 13.97 | 13.53 / 13.51 | 10.14 / 10.23 | 10.01 / 10.28 |
| 7,583 | 14.03 / 14.05 | 13.64 / 13.60 | 11.78 / 11.76 | 11.63 / 11.63 |
| 30,391 | 14.58 / 14.63 | 14.21 / 14.25 | 11.70 / 11.61 | 11.59 / 11.58 |

Without the draft, 0.4 ms a token at every depth (+2.6 to 3.5 %). With the MTP head, +0.4 to 2.5 %: the
kernel takes one-row steps, and most of the head's steps are verify forwards of two to four rows.

## The preset with 089 (`gates.sh`, `gates.txt`, `mix_plain.sh`, `mix-plain.txt`)

Every served gate passes: capabilities 3/3, thinking VERIFIED, and STRONG on codegen, defaults, sessions, vision
and tool edit. Penalties PASS, interleaved sessions keep their code words, and the log has no tracebacks and no
kernel failures. No quality eval, since decode is bit-identical.

The six-prompt mix, decode tok/s:

| | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| MTP head (`mix-089.json`) | 73.6 | 89.9 | 72.9 | 90.5 | 81.7 |
| No draft (`mix-plain-089.json`) | 81.6 | 81.7 | 79.9 | 80.1 | 80.8 |

Prose decodes 10 % slower with the head loaded than without it (issue #69).

## Files

`run.sh`, `fidelity.py`, `fidelity.json`, `census-*.json`, `host-split.jsonl`, `<arm>.json`, `<arm>.out`,
`compare-*.md`, `gates.sh`, `gates.txt`, `mix_plain.sh`, `mix-plain.txt`, `mix-089.json`, `mix-plain-089.json`,
`tool-edit.json`, `penalties.json`, `interleaved.json`. Logs stay on the rig.
