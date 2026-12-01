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
(60.9 against 62.8): the preset's draft pays at short depth and not at this one.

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

## nemotron-30b (`nemotron_parts_ab.sh`)

95.4 tok/s at 948 prompt tokens and 92.0 at 7,572 with one submission, 95.4 and 91.8 with five parts: no difference,
so the preset keeps the single submission.

## Gates at the new defaults (`gates/`)

| Preset | validator | thinking | vision | codegen | defaults |
|---|---|---|---|---|---|
| gemma4 | 3/3 | VERIFIED | STRONG | STRONG 8/8 | STRONG |
| inkling2 | 3/3 | VERIFIED | not run (text only) | STRONG 8/8 | STRONG |

Not covered: sampled decoding and `gemma4-31b`; depth past 8K only through the regression baselines (32K).
