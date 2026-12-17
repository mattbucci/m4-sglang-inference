# Qwen4's hyper-connection reads in two kernels (patch 088, issue #67)

Rapid-MLX's ablation (`../qwen4-rapid-mlx/`) found its fused hyper-connections to be its largest Qwen4 decode
path, worth 3 ms of a 10.8 ms token. Patch 086 already took the arithmetic of mlx-lm's `GatedResidual` into
three kernels. The group RMSNorm and both quantized projections stayed MLX's own, about seven launches a
module, 80 modules a step.

Patch 088 runs a decode row's whole read in two kernels, adapted from Rapid-MLX 1.1.9's
(`qwen4_hc_kernels.py`). The first does the norm and the down projection with its inject rows. The second
does SiLU, the up projection, the sigmoid and the stream mean. The MoE read also takes the mixer's write
(`hyper + x * gate`) into its norm kernel. `SGLANG_MLX_QWEN4_HC_KERNELS=1`, on in the `qwen4` preset.

## Raw MLX (`run.sh`, `run2.sh`; `mlx-community/Qwen4-35B-A3B-4bit`, 086's folds, 200 MB command buffer)

| | Patch 086 | + 088 |
|---|--:|--:|
| Primitives a step, 24-token prompt (`census-*.txt`) | 3,951 | 3,071 |
| Primitives a step, 8K prompt | 4,641 | 3,761 |
| Pipelined step, 24 tokens, ms (`run2/host-split.jsonl`, 086 / 088 / 088 / 086) | 13.75 / 13.64 | 12.63 / 12.46 |
| Building the graph in Python, ms | 3.60 / 3.64 | 3.38 / 3.47 |
| `mx.async_eval` (MLX walking and encoding it), ms | 10.16 / 10.00 | 9.24 / 8.99 |
| Waiting for the GPU, ms | 0.01 | 0.01 |

The step stays bound by the host: the GPU is never waited on. The first version built each kernel's template
and output shapes on every call. That added 0.5 ms of Python a step (`host-split.jsonl`, build 4.06 against
3.56) and left the step 0.78 ms faster instead of 1.15. Launch plans are now built once per input shape.

## Teacher-forced decode fidelity (`fidelity.py`, `fidelity.txt`)

The kernels run only on decode rows, so the check prefills 1,024 tokens of this repository's README and then
feeds the next 1,024 tokens one step at a time. The reference is one cold prefill over all 2,048 tokens.

| Decode steps | KL mean against the reference | p99 | Same greedy token |
|---|--:|--:|--:|
| stock mlx-lm | 0.00774 | 0.088 | 95.90 % |
| patch 086 | 0.00774 | 0.093 | 96.00 % |
| patch 086 + 088 | 0.00856 | 0.148 | 96.00 % |

Patch 088 moves 086's distribution by KL 0.0066 (96.4 % same greedy token), as far as 086 moved the stock
one (0.0067, 96.6 %). Both are within the gap between Qwen4's decode and prefill paths.

## Served (`decode_ab.py`, 479 / 3,799 / 7,583 / 30,391 tokens, greedy, 256 tokens, display asleep)

Second round (`run2/`): the kernels on one-row steps, launch plans cached. Arms run base, 088, 088, base.

| Prompt tokens | Without the draft, 086 | + 088 | With the MTP head, 086 | + 088 |
|--:|--:|--:|--:|--:|
| 479 | 13.57 / 13.42 ms | 12.70 / 12.71 | 9.38 / 9.39 | 9.12 / 9.09 |
| 3,799 | 14.81 / 14.71 | 13.94 / 13.95 | 10.26 / 10.27 | 10.04 / 10.28 |
| 7,583 | 14.91 / 14.85 | 14.03 / 13.88 | 14.49 / 14.41 | 11.78 / 11.77 |
| 30,391 | 15.44 / 15.51 | 14.48 / 14.55 | 11.48 / 11.73 | 11.59 / 11.66 |

- **Without the draft, 0.8 to 1.0 ms a token faster at every depth**: 74.1 to 78.7 tok/s at 479 tokens,
  64.7 to 68.9 at 30K (+6 to 7 %). The repeated arms agree within 1.1 %.
- **With the MTP head**, +3 % at 479 tokens and level at 3,799 and 30,391. At 7,583 the 088 arms write
  different text, which the head drafts better on, so that row compares two texts, not two kernels.
- **The kernels take only one-row steps.** In the first round (`compare-mtp.md`, `logs/mtp-*-serve.log`) they
  also ran on the head's verify forwards. With the same drafts and the same 167 of 169 kept, waiting on a
  four-row verify forward went from 5.3 to 6.0 ms. Each input row gets its own threadgroups and reads both
  projections again, where MLX's quantized matmul serves the rows from one read.

## The preset with 088 (`gates.sh`, `gates.txt`)

Every served gate passes on the preset with 088 on: capabilities 3/3, thinking VERIFIED, and STRONG on codegen,
defaults, sessions, vision and tool edit. Penalties PASS, interleaved sessions keep their code words, and the
log has no tracebacks and no kernel failures. The quality run (`--no-thinking`, filed as
`benchmarks/quality/Qwen4-35B-A3B-mtp.json`) scores MMLU 75/100, HumanEval 17/20, LAB-Bench 68/175 and needle
3/3; the same command without 088 scored 74, 17, 69 and 3/3.

The six-prompt mix (`draft_mix_decode.py`, tok/s; `mix-088.json`, `mix-plain-088.json`):

| | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| MTP head, without 088 (`../qwen4-mtp-heads/`, two runs) | 71.6 | 89.8 | 70.6 | 86.0 | 79.5 |
| MTP head, with 088 | 73.5 | 91.2 | 71.3 | 90.0 | 81.5 |
| No draft, with 088 | 80.1 | 80.1 | 78.5 | 78.5 | 79.3 |

**Without a draft, prose decodes faster than with the head.** The adaptive policy's step costs
(`dspark_policy.QWEN4_STEP_MS`) were measured before 088 and the Dec 7 head, and it keeps drafting on prose
where a draft no longer pays.

## Files

`run.sh` (first round: census, host split, fidelity, served), `run2.sh` and `run2/` (second round), `gates.sh`,
`gates.txt`, `fidelity.py`, `fidelity.json`, `census-*.json`, `host-split.jsonl`, `<arm>.json`, `<arm>.out`,
`compare-*.md`, `mix-088.json`, `mix_plain.sh`, `mix-plain.txt`, `mix-plain-088.json`, `tool-edit.json`, `penalties.json`, `interleaved.json`. Logs stay on the rig.
