# Performance ceiling

What the M4 Pro allows, where each preset stands against it, and what sits in the gap.
Receipts: `benchmarks/perf/2026-11-13/ceiling/` (hardware probe), `benchmarks/perf/2026-12-15/ceiling/`
(report), chart `benchmarks/all_models_ceiling.png`.

![Measured tok/s as a share of the hardware ceiling](../benchmarks/all_models_ceiling.png)

## Two limits

| Limit | Binds | Measured on this machine | How |
|---|---|---|---|
| Memory bus | decode | 243 GB/s GPU streaming read (CPU, 10 threads: 240 GB/s; nominal 273 GB/s) | `mlx_hardware_ceiling_probe.py`, `bandwidth` rows |
| GPU arithmetic | prefill | 7,534 GFLOPS bf16 matmul (fp32: 6,660; 4-bit quantized matmul at 4,096 rows: 5,899) | same probe, `compute` rows |

**Decode** streams every weight a token's matmuls touch plus every cached key and value its
attention layers read, once per token. The ceiling at depth d is the bus rate over
(weight bytes per token + KV bytes at d). **Prefill** reuses each weight across the rows of a
chunk, so it is bound by arithmetic: the ceiling is the matmul rate over (2 FLOPs per active
weight + attention over the prefix). Bytes and FLOPs come from the safetensors headers and
`config.json`; for MoE only the routed top-k experts count.

The ceiling leaves out recurrent state (DeltaNet, Mamba2), activations, sampling and the host,
so it is optimistic: a preset at 90 % is on the wall. Regenerate with
`python scripts/bench/ceiling_report.py --hardware <probe receipts> --out <json> --chart <png>`
(`--doc-table` prints the table below). A checkpoint's bytes and FLOPs are kept in
`benchmarks/checkpoint-costs.json`, so a preset whose weights are not on disk stays in the report.

## Where each preset stands

Measured tok/s, ceiling, and share. Decode and prefill rungs are the ones the fleet charts draw.
The ceiling is for one token per pass over the weights: a preset that drafts (`qwen36-27b`,
`gemma4-31b`) verifies several and passes it.

| Preset | Weights read per token | Decode 1K | Decode 32K | Prefill 1K | Prefill 32K |
|---|---:|---:|---:|---:|---:|
| qwen36 | 1.67 GB | 104.2 of 143.7 (72 %) | 65.5 of 103.8 (63 %) | 831 of 1,519 (55 %) | 559 of 997 (56 %) |
| coder-30b | 1.71 GB | 88.6 of 134.0 (66 %) | 33.0 of 49.2 (67 %) | 981 of 1,285 (76 %) | 333 of 411 (81 %) |
| qwen3-moe | 1.71 GB | 89.1 of 134.0 (66 %) | 33.1 of 49.2 (67 %) | 969 of 1,285 (75 %) | 342 of 411 (83 %) |
| nemotron-30b | 2.03 GB | 91.8 of 119.5 (77 %) | 78.8 of 109.8 (72 %) | 763 of 1,159 (66 %) | 632 of 948 (67 %) |
| flint (oQ8e) | 2.67 GB | 71.5 of 88.7 (81 %) | 55.0 of 67.0 (82 %) | 914 of 1,563 (58 %) | 590 of 900 (66 %) |
| flint (int4) | 1.45 GB | 109.9 of 159.9 (69 %) | 76.6 of 100.0 (77 %) | 940 of 1,558 (60 %) | 596 of 889 (67 %) |
| gemma4 | 2.16 GB | 74.7 of 100.9 (74 %) | 49.0 of 65.5 (75 %) | 695 of 1,174 (59 %) | 522 of 950 (55 %) |
| qwen4 | 1.90 GB | 96.1 of 126.3 (76 %) | 76.5 of 124.9 (61 %) | 736 of 1,319 (56 %) | 648 of 1,263 (51 %) |
| qwen35-9b-8bit | 8.43 GB | 27.4 of 28.7 (96 %) | 23.4 of 25.5 (92 %) | 405 of 542 (75 %) | 340 of 471 (72 %) |
| devstral | 13.92 GB | 16.5 of 17.2 (96 %) | 12.1 of 12.6 (96 %) | 141.8 of 167.9 (84 %) | 118.3 of 136.3 (87 %) |
| qwen36-27b | 14.42 GB | 28.4 of 16.8 (169 %, drafted) | 20.9 of 14.7 (142 %, drafted) | 121.2 of 154.1 (79 %) | 107.4 of 136.6 (79 %) |
| qwen35 | 14.42 GB | 15.0 of 16.8 (89 %) | 13.1 of 14.7 (89 %) | 125.2 of 154.1 (81 %) | 107.3 of 136.6 (78 %) |
| gemma4-31b | 16.31 GB | 23.0 of 14.0 (164 %, drafted) | 18.8 of 10.8 (174 %, drafted) | 102.5 of 126.5 (81 %) | 87.7 of 114.8 (76 %) |
| qwen3-32b | 17.99 GB | 12.2 of 13.3 (92 %) | 7.5 of 9.1 (82 %) | 105.4 of 118.7 (89 %) | 66.4 of 77.9 (85 %) |

At 130K qwen36 decodes 44.7 of 56 (80 %) and Flint int4 38.9 of 47 (84 %): the KV read
dominates the step and the fixed costs below shrink in proportion.

## Where the gap is

**Dense decode is on the memory wall (82 to 96 %).** No scheduling or kernel work moves it.
Only fewer bytes per token do: a lower-bit recipe, or a drafter that verifies several tokens
on one pass over the weights, which is how `qwen36-27b` and `gemma4-31b` reach 142 to 174 %
of the one-token ceiling.

**MoE decode is paced by the GPU beyond its bytes (60 to 77 %).** A step reads 1.5 to 2.7 GB,
which the bus moves in 6 to 11 ms, and the GPU spends another 2 to 4 ms. On qwen36 the folded
step is 9.7 ms at 512 tokens against 7.9 to 8.2 ms of bytes. By block, GPU time at 1K:
- the 30 GatedDeltaNet mixers, 3.9 ms;
- the 40 MoE blocks, 4.9 ms;
- the 10 attention mixers, 1.4 ms.

Spinning host work into each pipelined step costs qwen36 nothing up to about 2 ms, and Flint
up to about 1 ms on its int4 build. Served qwen36 matches its raw step within 0.2 ms. So fewer launches do not
shorten these steps. Folding qwen36's GatedDeltaNet between its projections into one kernel
left the step unchanged, because the mixer's time is its projections.

Small matrices read slower than the bus. One-row quantized matmuls on 2,048-wide weights
stream at 123 to 162 GB/s in isolation, against 169 to 179 GB/s on 4,096 and 8,192-wide ones,
and an expert's matrices are smaller still. Detail: `benchmarks/perf/2026-12-19/moe-host-delay/`,
`benchmarks/perf/2026-12-19/qwen36-gdn-kernel/`, `benchmarks/perf/2026-11-10/micro/VERDICT.md`.

**Qwen4's step is paced by the GPU at 11.5 ms against 7.8 ms of bytes.** Its four residual
streams and their gated mixing made a decode step of about 6,000 MLX primitives, and the step
was the host walking that graph. Patches 086 and 088 to 091 cut the graph to about 1,560
primitives (1,670 past the sparse-attention budget), and the preset raises MLX's command-buffer limit
to 200 MB. Now a host delay spun into each
pipelined step costs nothing up to 3 ms: the GPU sets the pace, and its wait hides inside
`mx.async_eval`, so a near-zero wait at hand-over does not mean the host is the limit. What is
left is GPU work beyond the bytes: launches that each cost GPU time, and casts on the step.
Rapid-MLX decodes the same checkpoint 0.9 to 1.4 ms a token faster from 479 to 30K tokens.
Detail: `benchmarks/perf/2026-12-15/qwen4-step/`, `benchmarks/perf/2026-12-19/qwen4-moe-kernels/`,
`benchmarks/perf/2026-12-19/qwen4-qsa-decode/`.

**Mid-depth attention (8K to 32K) is the weakest decode rung on the Qwen3 MoE pair (60 %).**
48 full-attention layers with 4 KV heads read 98 KB per context token, five times qwen36,
and the attention kernel reads the cache at a lower rate than a plain stream.

**Prefill is arithmetic-bound and the presets reach 54 to 88 % of the best matmul rate.**
Dense presets sit at 77 to 88 %; what is left is the quantized kernel (78 % of the bf16
rate in isolation) and attention. qwen36 and Flint oQ8e sit lowest at 54 and 58 %: the recurrent
layers and routed experts run many small launches per chunk instead of a few large matmuls.

**Several streams.** Decode is bound by reads of weights that streams share, so batching is
where throughput above the single-stream ceiling comes from: coder-30b reaches 181 tok/s
aggregate at 8 streams against a 134 tok/s single-stream ceiling. qwen36 stays flat near
104 tok/s on the preset default and reaches 205 with `SGLANG_MLX_BATCH_MROPE_DECODE=1`.

## Against other engines on this chip

Flint int4 is the one checkpoint with published M4 Pro numbers from other engines.

| Engine | Decode 1K | Share of ceiling | Decode 128K | Share of ceiling |
|---|---:|---:|---:|---:|
| Kapitsa | 124.3 | 78 % | 45.7 | 98 % |
| rec | 126.5 | 79 % | 35.2 | 76 % |
| This stack | 109.9 | 69 % | 38.9 | 84 % |
| llama.cpp | 77.5 | 48 % | 23.8 | 51 % |

The best published short-context decode is 79 % of the ceiling, so about 1 ms of this
stack's fixed step cost is known to be removable and the last 20 % is unclaimed by anyone.
Kapitsa's deep decode shows the attention read can run at the bus rate. Prefill here is 91 to
101 % of Kapitsa's past 1K. Sources: [Kapitsa pull 290](https://github.com/nace-ai/kapitsa/pull/290),
[Kapitsa pull 286](https://github.com/nace-ai/kapitsa/pull/286), [rec](https://github.com/recursive-oss/rec).

## What would move each number

| Lever | Bound it attacks | Estimated size |
|---|---|---|
| Faster small quantized matvecs (experts and projections at 2,048 wide and below) | GPU time beyond the bytes on MoE steps | 2 to 4 ms a step on qwen36 and Flint; no kernel here beats MLX's yet |
| Less GPU work per Qwen4 step (Rapid-MLX's fused sparse-attention decode, casts and small launches left on the step) | GPU time beyond the bytes | the step is 11.5 ms against 7.8 ms of bytes; Rapid-MLX is 0.9 to 1.4 ms faster |
| Single-query attention kernel reading KV at the bus rate | deep decode | up to 20 % at 128K on Flint, less on qwen36 |
| Batched decode on by default for hybrid presets | shared weight reads | 2x aggregate at 8 streams on qwen36 |
| Drafter for the dense 27B | bytes per token | the only route past 16.8 tok/s |
| Larger fused launches in recurrent and expert prefill | arithmetic utilisation | qwen36 prefill from 54 % toward the 80 % the Qwen3 MoE pair reaches |
