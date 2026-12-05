# Qwen4's MTP head as a draft (patch 081)

The release keeps a one-layer multi-token-prediction head that MLX conversions drop;
`scripts/fetch_qwen4_mtp.py` takes its 31 tensors (1.72 GB bf16) from `Qwen/Qwen4-35B-A3B` by byte
range. The head loads 8-bit. SGLang v1.0.0 + 71 patches, env `sglang-100-qwen4`.

## Would it pay? (`qwen4_mtp_probe.py`, `probe-8bit.json`, raw MLX)

| | prose | code |
|---|---:|---:|
| Teacher-forced next-token match | 74.2 % | 89.1 % |
| First draft accepted / first two / first three | 76 / 44 / 10 % | 93 / 62 / 27 % |

Target forward ms by rows: 22.7 / 26.9 / 31.1 / 35.3 for 1 / 2 / 3 / 4 rows at 1K, 24.6 / 30.7 /
34.4 / 38.9 at 8K; a head step 2.2 ms. A second row costs a fifth of a step, unlike `qwen36`.

## Served (`arms.sh`, `mix-*.json`): draft_mix_decode, three prose and three code prompts, 200 tokens

| Arm | greedy prose | greedy code | sampled prose | sampled code |
|---|---:|---:|---:|---:|
| plain | 53.4 | 53.7 | 52.8 | 53.4 |
| 1 draft | 61.9 | 70.8 | 58.3 | 68.3 |
| 2 drafts | 57.4 | 74.5 | 52.7 | 72.0 |
| 3 drafts | 49.3 | 66.4 | 46.6 | 60.4 |
| 0 to 2, adaptive | 61.1 | 72.9 | 55.4 | 70.1 |
| 0 to 3, adaptive (preset default) | 61.4 | 73.8 | 58.4 | 69.4 |

The adaptive policy (`qwen4_policy`: step costs from these arms, the probe's acceptance as the
prior) is within a point of the best fixed count in every column but sampled code.

Depth (`dspark_depth_decode.py`, 256 greedy tokens on repo text): 72.7 / 59.7 tok/s at 1,046 /
23,105 prompt tokens with the head, 59.4 / 55.2 without (`depth-*.json`).

## Gates with the head on (`gates.sh`, `gates.txt`)

validate 3/3, thinking VERIFIED, codegen, defaults, sessions (worst follow-up 4.06 s), vision,
video and tool edit (6/6) STRONG, penalties PASS, the image prefix check PASS, three interleaved
conversations 0.17 s on follow-ups with code words right; no traceback.

## Quality with the head on (`benchmarks/quality/Qwen4-35B-A3B-mtp.json`)

`eval_and_chart.py --no-thinking`, the same settings as the plain run: MMLU 78 % (plain 81 %),
HumanEval (base completion) 80 % (65 %), LAB-Bench 30.9 % (31.4 %), needle 2 of 3 (the same 1K
refusal). Every difference is inside the sampling error of 100 / 20 / 175 questions.

## Greedy text and the target's distribution

Greedy text with the head parts from plain greedy text after 47 to 323 characters of 200-token
answers, always at a token where the plain run's second choice is the head run's pick (margins
0.125 to 1.0 nats, `divergence-margins.txt`). `qwen4_verify_vs_plain.py` (`verify-vs-plain.json`)
decodes the same stream the drafting way against one-row decode: with oracle drafts (nothing cut)
the KL from one-row decode is 0.075 mean, 2.06 at the worst position; with drafts that are always
wrong (every forward cut back) 0.077 and 2.06. The rollback adds nothing; the rest is how Qwen4's
arithmetic moves with the rows of a forward, the same class as the chunk-size noise of its prefix
cache (`../../2026-12-04/qwen4/`, first-step KL up to 0.087 between 1024- and 2048-token chunks).
