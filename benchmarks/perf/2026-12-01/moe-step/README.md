# Early submission on drafted steps: gemma4 and inkling2 (patch 075, issue #25)

The census of a raw Gemma 4 26B-A4B decode step (`census-gemma4-stock.json`, `scripts/bench/mlx_decode_census.py` with
Gemma knock-outs) reads 14.2 ms pipelined and 2,162 primitives against about 9.6 ms of weight reads at the bus rate; the
router knocks out to zero, so a fused router has nothing to recover. The served step was 16.1 ms, 1.9 ms over the raw
loop: host time between submissions, which patch 038 (`SGLANG_MLX_DECODE_SUBMIT_PARTS`) hands to the GPU. The `gemma4`
and `inkling2` presets did not set it, and it only fired on one-token forwards, so a drafter's verify forward (the
anchor plus its drafts) never submitted early. Patch 075 lets a forward of up to 16 tokens submit, and marks the
language model's layers in native cache mode (Inkling), where the layout lists cache entries.

One server per arm, arms in mirrored order, display asleep, greedy, 256 tokens, medians. Results are bit-identical by
construction; the text hashes of every pair of arms are equal.

## gemma4 (`gemma4_parts_ab.sh`, `gemma4_draft_parts_ab.sh`, `decode_ab.py`)

| Arm | 957 prompt tokens | 7,599 prompt tokens |
|---|---:|---:|
| No draft, one submission | 62.1 tok/s | 58.4 |
| No draft, five parts | 67.5 (+8.7 %) | 62.8 (+7.5 %) |
| Draft, one submission | 75.6 | 59.0 |
| Draft, five parts, patch 038 only | 75.5 | 59.2 |
| Draft, five parts, patch 075 | 80.4 (+6.3 %) | 60.9 (+3.2 %) |

Cold prefill of 7,599 tokens over eight boots per arm (`gemma4_cold_prefill_ab.sh`, `gemma4-cold-prefill.txt`): 11.96 s
with one submission, 11.92 s with five parts. At 7.6K the draft arm is slower than the no-draft arm with five parts
(60.9 against 62.8): that prompt's drafts are kept 61 % of the time (next section but one).

## inkling2 (`inkling2_parts_ab.sh`, `dspark_depth_decode.py`; `gates_and_arms.sh`, `concurrent_decode_probe.py`)

| | One submission | Five parts |
|---|---:|---:|
| Thinking reply at 1,096 prompt tokens, DSpark | 41.2 tok/s | 46.2 (+12.2 %) |
| Thinking reply at 7,708 prompt tokens, DSpark | 26.7 | 29.3 (+10.0 %) |
| 1 stream, 180-word prompt | 48.6 | 53.6 (+10.3 %) |
| 2 streams, aggregate | 48.6 | 57.2 (+17.7 %) |
| 4 streams, aggregate | 71.2 | 77.6 (+9.0 %) |

First token at 7.7K: 17.2 and 18.7 s with one submission, 17.5 and 18.5 s with five parts.

## Dense 27B (Qwen3.8-27B with its DSpark draft, `gates_and_arms.sh`)

31.8 and 31.3 tok/s with one submission, 31.4 and 32.0 with five parts at 948 prompt tokens: no difference, so the
`qwen36-27b` preset keeps the single submission.

## gemma4 draft count by acceptance (patch 076; `gemma4_rows_cost.sh`, `gemma4_adaptive_ab.sh`)

The 7.6K prompt is not slower with the draft because of depth: its drafts are kept 61 % of the time, against 98 % on the
1K and 28K prompts. Step cost by verify rows, proposal included (`gemma4-rows-k*.json`, decode time over forwards):

| Prompt tokens | 1 row | 2 rows | 3 rows |
|---|---:|---:|---:|
| 957 | 14.9 ms | 24.8 | 34.6 |
| 7,599 | 15.8 | 26.0 | 36.1 |
| 27,840 | 18.5 | 32.0 | 44.9 |

A verify row costs two thirds of a plain step, so one draft pays above about 65 % acceptance (73 % at 28K).
`SGLANG_MLX_DSPARK_ADAPTIVE=1 SGLANG_MLX_DSPARK_DRAFTS=2` picks 0 to 2 drafts per step from these costs and the
request's own acceptance. Greedy unless marked, tok/s, means over the boots listed:

| Arm (boots) | Prose | Code | Prose, sampled | Code, sampled | 957 | 7,599 | 27,840 |
|---|---:|---:|---:|---:|---:|---:|---:|
| No draft (2) | 73.6 | 73.6 | 71.1 | 70.8 | 67.1 | 63.2 | 54.6 |
| One draft, the preset default (4) | 76.5 | 84.4 | 71.7 | 79.8 | 79.4 | 62.0 | 61.7 |
| Adaptive, prior 0.80 / 0.72 (2), as shipped | 74.2 | 83.0 | 71.1 | 80.0 | 84.9 | 76.1 | 64.0 |
| Adaptive, prior 0.80 / 0.68 (2) | 74.9 | 83.0 | 71.6 | 78.8 | 84.1 | 71.0 | 63.9 |
| Adaptive, prior 0.61 / 0.40 (2) | 74.4 | 81.4 | 71.6 | 78.6 | 77.1 | 68.1 | 54.4 |

Prose and code are six 256-token replies to short prompts (`draft_mix_decode.py`); the three depth columns are one
256-token reply each (`decode_ab.py`). The adaptive arm wins where a reply's acceptance is far from the default's
assumption (+6.9 % at 957, +22.7 % at 7,599, +3.7 % at 27,840) and loses 1.7 to 3.0 % on the short greedy mix, so it
ships opt-in and the preset keeps one fixed draft. A prior below the break-even point (last row) starts every request
undrafted and takes 16 steps per probe to recover. The adaptive arms of the last two rounds ran after their fixed arm
in both rounds, not mirrored.

## nemotron-30b (`nemotron_parts_ab.sh`)

95.4 tok/s at 948 prompt tokens and 92.0 at 7,572 with one submission, 95.4 and 91.8 with five parts: no difference,
so the preset keeps the single submission.

## Gates at the new defaults (`gates/`)

| Preset | validator | thinking | vision | codegen | defaults |
|---|---|---|---|---|---|
| gemma4 | 3/3 | VERIFIED | STRONG | STRONG 8/8 | STRONG |
| inkling2 | 3/3 | VERIFIED | not run (text only) | STRONG 8/8 | STRONG |

Not covered: sampled decoding and `gemma4-31b`; depth past 8K only through the regression baselines (32K).
