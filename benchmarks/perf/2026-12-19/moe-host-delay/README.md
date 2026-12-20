# Is decode on qwen36 and Flint paced by the host or the GPU? (issue #25)

`scripts/bench/mlx_host_delay_probe.py` runs a preset's pipelined decode loop in raw MLX, with its folds and
its submission in parts. It spins a fixed host delay after each hand-over to the GPU. A step paced by the GPU
absorbs the delay up to its host slack; one paced by the host grows by the delay at once. Display asleep.

## The host-delay test (`run.sh`, `qwen36.json`, `flint-int4.json`, `qwen4.json`)

Ms a step at 24 / 8K tokens:

| Added host work a step | qwen36 (030, 031, 037 folds) | Flint int4 (its fused MoE block) | Qwen4 (030, 086, 088 to 091) |
|--:|--:|--:|--:|
| 0 ms | 9.61 / 10.60 | 8.91 / 10.57 | 11.52 / 12.63 |
| 1 ms | 9.62 / 10.63 | 9.05 / 10.54 | 11.60 / 12.42 |
| 2 ms | 9.83 / 10.82 | 9.75 / 11.26 | 11.50 / 12.42 |
| 3 ms | 10.78 / 11.80 | 11.10 / 12.66 | 11.51 / 12.42 |
| 4 ms | 12.16 / 13.18 | 12.08 / 13.53 | 11.50 / 12.41 |
| 6 ms | 14.17 / 15.21 | 14.11 / 15.59 | 12.38 / 12.99 |

Each preset is paced by the GPU, with this much host slack:

| Preset | Slack |
|---|--:|
| qwen36 | about 2 ms |
| Flint int4 | about 1 ms |
| Qwen4 | about 5 ms |

Fewer launches alone would not shorten any of them; the step needs less GPU work. `flint-oQ8e`'s mixed
quantization does not load through the census's loader, so Flint is measured on its int4 build.

## qwen36 served against raw (`served.sh`, `qwen36-served.json`, `qwen36-raw.json`)

`decode_ab.py` on the preset as shipped, against the raw step at the same depths:

| Prompt tokens | 479 / 512 | 3,799 / 4K | 7,583 / 8K | 30,391 / 32K |
|---|--:|--:|--:|--:|
| Served, ms a token | 9.88 | 10.24 | 10.67 | 12.82 |
| Raw MLX, ms a step | 9.68 | 10.14 | 10.45 | 13.03 |

The server adds 0.2 ms at most. The tripwire's 12.4 ms at 8K comes from its recipe (random tokens, 64 outputs).

## Where qwen36's GPU time goes (`qwen36_parts.py`, `qwen36-parts.json`)

One decode row at 1K, each part repeated in one graph:

| Part | GPU ms a call | Layers | Ms a step |
|---|--:|--:|--:|
| GatedDeltaNet mixer (projections, 031's front, the delta rule, the gated norm) | 0.133 | 30 | 3.99 |
| MoE block (030's router and combine) | 0.122 | 40 | 4.89 |
| Attention mixer | 0.139 | 10 | 1.39 |

The pipelined step is 9.90 ms. Qwen4's GatedDeltaNet runs the same geometry (16 key and 32 value heads of
128, a conv of four) in one kernel between its projections (patch 089): 0.083 to 0.105 ms a call with the
projections. qwen36's router reads bf16 logits, so the per-token weight cast that patch 090 removed on Qwen4
does not exist here.

## Files

`run.sh`, `served.sh`, `qwen36_parts.py`, `*.json`, `*.out`. Logs stay on the rig.
