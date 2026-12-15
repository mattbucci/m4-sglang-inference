# Qwen4 decode step: bound by the host, 16.9 to 13.7 ms with fewer primitives and larger command buffers (issue #25, patch 086)

`mlx-community/Qwen4-35B-A3B-4bit` (mlx-lm's `qwen4_exp`, ml-explore/mlx-lm#2141), SGLang v1.0.0 with the
patch series through 086, `sglang-100-qwen4` env, the display asleep for every timed arm
(`scripts/bench/quiet_gpu.sh`). On the ceiling report the production preset decoded at 45 to 54 % of what
the memory bus allows, the furthest from its ceiling on the fleet.

## 1. Where the step goes (`census-qwen4-stock.*`, `host_split.py`, raw MLX, no server)

| | 24 tokens | 8,192 tokens |
|---|---:|---:|
| Step, pipelined | 16.73 ms (59.8 tok/s) | 18.66 ms (53.6 tok/s) |
| Weight reads at the bus rate (1.90 GB a token) | 7.8 ms | 7.8 ms |
| Primitives in one step's graph | 5,981 | 6,671 |
| GPU busy while stepping | 80 % | 83 % |

`host_split.py` times the three things the host does in a pipelined step (`host-split.jsonl`):

| | Build the graph (Python) | `mx.async_eval` | Wait for the previous token | Step |
|---|---:|---:|---:|---:|
| Stock, 24 tokens | 3.09 ms | 13.72 ms | 0.003 ms | 16.86 ms |

The wait is zero: the previous token is always there when the host asks. The step is the host walking
6,000 graph nodes and encoding their Metal commands, with the GPU idle a fifth of the time. qwen36, a
generation back, runs about 1,850 primitives in a 10.2 ms step and is bound by the GPU.

Step time with a module family replaced by a pass-through (its matmuls go too, so this is an upper
bound on what folding the family can return):

| Family | Modules | 24 tokens | 8,192 tokens |
|---|---:|---:|---:|
| MoE block, whole | 40 | 6.11 ms | 6.47 ms |
| of which routed experts | 40 | 3.08 | 3.13 |
| GatedDeltaNet | 30 | 4.36 | 4.61 |
| Hyper-connections (`GatedResidual`, two a layer) | 80 | 3.67 | 3.99 |
| Sparse attention | 10 | 1.42 | 3.11 |
| PLE n-gram embedding | 1 | 0.76 | 0.69 |
| Embedding, final mixer, head, loop | | 1.54 | 1.52 |

## 2. Fewer primitives (patch 086), then fewer commits

Raw pipelined step at 24 tokens (`census-qwen4-*.txt`, `host-split.jsonl`):

| Arm | Primitives | Step | tok/s |
|---|---:|---:|---:|
| Stock | 5,981 | 16.73 to 16.86 ms | 59.3 to 59.8 |
| Fused MoE router on Qwen4's block | 5,501 | 16.70 | 59.9 |
| Hyper-connection kernels | 4,541 | 16.08 | 62.2 |
| Both | 4,061 | 15.69 | 63.7 |
| Same-input linears as one matmul, alone | 5,871 | 17.65 | 56.6 |
| All three | 3,951 | 15.54 to 15.69 | 63.7 to 64.3 |
| All three, `MLX_MAX_MB_PER_BUFFER=200` | | 13.73 | 72.8 |
| All three, `MLX_MAX_MB_PER_BUFFER=400` | | 13.75 | 72.7 |
| All three, `MLX_MAX_OPS_PER_BUFFER=100` | | 15.43 | 64.8 |
| All three, 100 operations and 400 MB | | 13.21 to 13.36 | 74.9 to 75.7 |
| All three, 400 operations and 1,000 MB | | 13.42 (wait 3.5 ms: the GPU is the limit) | 74.5 |
| Stock, 100 operations and 400 MB | 5,981 | 15.45 | 64.7 |

- Removing a third of the primitives returns 1.2 ms: most of what the kernels replace is reshapes and
  broadcasts that cost the host half a microsecond each.
- The linear groups cost 0.8 ms of Python on their own and pay only beside the other folds.
- MLX commits a command buffer every 50 operations or 40 MB. A Qwen4 step reads 1.9 GB, so the size limit
  alone forces about 48 commits a step; at 200 MB `mx.async_eval` drops from 12.2 to 10.0 ms.
- At 8,192 tokens: stock 18.90 ms, the folds 18.02, the folds with 200 MB 15.96, with 100 operations and
  400 MB 14.78.

## 3. Served (`served_ab.sh`, `mix_ab.sh`)

Without the draft, one cold greedy request of 256 tokens per depth, two boots an arm in ABBA order
(`served_ab.txt`; folds with 100 operations and 400 MB):

| | 1,093 tokens | 8,578 tokens | Cold prefill at 8.6K |
|---|---:|---:|---:|
| Preset before | 58.9 / 58.4 tok/s | 56.9 / 56.5 | 687 / 689 tok/s |
| Folds and larger buffers | 69.4 / 68.9 | 66.0 / 66.4 | 720 / 719 |

With the MTP draft (the preset) a single prompt cannot compare the arms: the kernels change the
arithmetic by a rounding, greedy text parts, and the two arms draft different text. The six-prompt mix
(`draft_mix_decode.py`, three prose and three code prompts, 200 tokens, twice each, greedy and at the
checkpoint's sampling) is the instrument (`mix_ab.txt`, `mix_k.txt`, `mix_policy.txt`):

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code |
|---|---:|---:|---:|---:|
| Preset before (three boots) | 69.8 to 70.2 | 82.5 to 82.8 | 61.6 to 66.5 | 78.3 |
| 200 MB buffer alone | 70.9 | 83.7 | 67.1 | 79.5 |
| Folds alone | 73.7 | 82.4 | 68.7 | 83.4 |
| Folds, 200 MB (two boots) | 76.1 to 76.8 | 84.5 to 86.4 | 70.8 to 73.8 | 84.8 to 85.3 |
| Folds, 100 operations and 400 MB | 74.9 | 83.7 | 73.1 | 83.6 |
| **Folds, 200 MB, refitted draft policy (two boots; the preset now)** | **76.7 to 76.9** | **85.9 to 86.6** | **71.9 to 72.6** | **85.0 to 86.0** |
| Folds, 200 MB, no draft | 73.9 | 73.8 | 72.4 | 72.5 |
| Folds, 200 MB, one draft fixed | 76.5 | 86.3 | 74.4 | 84.2 |
| Folds, 200 MB, two drafts fixed | 68.5 | 85.3 | 67.0 | 85.8 |
| Folds, 200 MB, three drafts fixed | 56.2 | 72.4 | 54.0 | 77.7 |

- The preset goes from a mean of 73.7 to 80.2 tok/s on the mix. With a draft the 200 MB limit beats the
  larger one: a drafting forward waits on the GPU, and bigger buffers reach it later.
- Plain decode is 73 tok/s served where it was 53 to 59, so the draft adds 10 % where it added 38 %. A
  plain step is 13.7 ms and a forward with one, two or three drafts 19.0, 22.6 and 26.3 ms before
  proposals (decode time over forwards on the fixed arms); `QWEN4_STEP_MS` in `dspark_policy.py` carries
  these.

## 4. Fidelity (`fidelity.py`, `fidelity.json`)

Teacher-forced over 4,096 tokens of this repository's README and agentic notes, against the stock model
prefilled in 2,048-token chunks:

| | KL, mean | KL, 99th percentile | Same greedy token |
|---|---:|---:|---:|
| Stock on 512-token chunks (the noise floor) | 0.0102 | 0.104 | 96.4 % |
| Fused router and hyper-connection kernels | 0.0108 | 0.124 | 96.2 % |
| The same on 512-token chunks | 0.0113 | 0.132 | 96.5 % |

The kernels move the distribution as far as a change of chunk size does. The linear groups are
bit-identical (`scripts/eval/test_qwen4_step_fold_unit.py`, 38 checks).

## 5. Gates (`gates.sh`, `gates.txt`) and the tripwire

The preset as shipped (folds, 200 MB, MTP draft with the refitted policy):

| Gate | Result |
|---|---|
| `validate_capabilities.py` | 3/3 |
| `probe_thinking.py` | THINKING VERIFIED |
| `probe_codegen.py`, `probe_defaults.py`, `probe_vision.py`, `probe_tool_edit.py` | STRONG, each |
| `probe_sessions.py` | STRONG (four conversations, worst follow-up 4.12 s) |
| `probe_penalties.py`, `probe_interleaved_sessions.py` | pass |
| Quality eval (`--no-thinking`) | MMLU 77/100, HumanEval 17/20, LAB-Bench 67/175, needle 3/3 through the reasoning retry; the preset before read 78/100, 16/20 and 54/175 |
| `scripts/test_patch_gates.sh` | 76/76 apply, byte-identical, 76/76 reject, 19/19 |
| Unit tests, `sglang-100-qwen4` env | 5 files, `test_qwen4_step_fold_unit.py` 38/38 |

No traceback in the serve log. Tripwire (`bench_regression.sh arm qwen4`, random-token prompts, 64 tokens):
71.4 / 68.2 / 65.1 tok/s at 1K / 8K / 32K with a 53.7 s first token at 32K, where the preset before read
67.9 / 62.9 / 56.5 and 55 s.

## 6. Compiled traces do not return host time (`compile_probe.py`, `compile-probe.jsonl`)

A `GatedResidual` and an MoE block are pure functions of their input on a decode row, so their forward
can run as an `mx.compile` trace: no Python per primitive. Raw MLX on the folded step, 200 MB buffer,
200 steps an arm, arms in ABBA order, display asleep, every arm the same 200 greedy tokens:

| Arm | Build the graph, ms | `mx.async_eval`, ms | Step, ms |
|---|---:|---:|---:|
| folds of patch 086 | 3.37 / 3.62 | 10.18 / 10.00 | 13.53 / 13.64 |
| + compiled `GatedResidual` (80) | 2.83 / 3.11 | 10.66 / 10.25 | 13.51 / 13.36 |
| + compiled MoE block (40) | 2.74 / 2.97 | 10.86 / 10.50 | 13.64 / 13.54 |
| + both | 2.27 / 2.57 | 11.27 / 10.79 | 13.54 / 13.36 |

What a trace saves in Python (up to 1.1 ms) comes back inside `mx.async_eval`, and the step stays at
13.4 to 13.6 ms in every arm. The cost of a primitive is in evaluating and encoding it, not in the Python
that names it: a compiled trace replays the same primitives. The levers left are the ones section 2 used,
fewer primitives a step (wider kernels) and fewer command-buffer commits.

`logs/` holds the serve logs; each arm's log carries its `enabled` lines.
