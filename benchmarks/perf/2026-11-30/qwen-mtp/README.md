# Qwen3.5-family MTP head as a draft (issue #29, patch 067), 2026-11-30

The head comes from the original checkpoint (`scripts/extract_qwen_mtp.sh`). One request unless noted;
`scripts/bench/draft_mix_decode.py` (three prose and three code prompts, 200 tokens each), tok/s.

## Qwen3.6-27B (`qwen36-27b/`)

| Arm | greedy prose | greedy code | sampled prose | sampled code |
|---|---|---|---|---|
| plain | 14.3 | 14.0 | 14.1 | 14.3 |
| 1 draft | 22.2 | 22.3 | 20.2 | 22.6 |
| 2 drafts (default) | 25.4 | 27.5 | 20.5 | 25.6 |
| 3 drafts | 23.8 | 31.0 | 20.3 | 27.9 |

The preset as shipped (four slots, radix cache; `qwen36-27b/preset/`). 256 greedy tokens on repo text:

| | 1K | 27.5K |
|---|---|---|
| no head (`depth-plain.json`) | 14.4 | 12.7 |
| head (`depth.json`) | 25.8 | 21.9 |

| Streams (180 random words as the prompt) | head, per stream / total | no head |
|---|---|---|
| 1 | 17.1 / 17.1 | 14.5 / 14.5 |
| 2 | 13.2 / 26.5 | 13.2 / 26.4 |
| 4 | 9.7 / 38.7 | 9.4 / 37.7 |

On the random-word prompt the head keeps 38 % of its drafts (73 to 86 of 224 to 250), against 70 to 90 %
on prose and code. Gates with the head: validator 3/3, thinking VERIFIED, vision STRONG, video STRONG,
codegen STRONG, defaults 8/8. Three conversations of 3K tokens taking turns: 24.3 s opening, 0.70 s on
follow-ups, code words right.

## qwen36, Qwen3.6-35B-A3B (`qwen36/`): opt-in

| Arm | greedy prose | greedy code | sampled prose | sampled code |
|---|---|---|---|---|
| plain | 95.0 | 94.9 | 92.5 | 92.9 |
| 1 draft | 90.8 | 99.1 | 82.4 | 94.8 |
| 2 drafts | 89.3 | 111.3 | 84.5 | 105.8 |

83 to 90 % of drafts are kept; a verify row and the head's own step cost more of this model's 10 ms step
than the kept tokens return on prose.

### qwen36 at depth (`qwen36/depth/`), 256 greedy tokens on repo text, tok/s

| Arm | 1K | 7K | 27.5K |
|---|---|---|---|
| plain | 92.8 | 89.0 | 74.9 |
| 1 draft | 88.2 | 83.6 | 52.8 |
| 2 drafts | 90.6 | 84.8 | 55.4 |
| 3 drafts | 84.5 | 77.3 | 56.1 |

These 256-token runs count the head's one-time prompt feed (about 1.4 s at 27.5K) as decode. With
per-forward timing in the server log (`MLX lookup decode` line), three drafts at 27.5K read 65.2 tok/s
in steady state: 8.8 ms proposing and about 35 ms for the four-row verify, which is the raw model's own
cost (33 ms; 23 ms at 1K), for 2.8 tokens, against 13.4 ms a token plain. Each extra row costs this MoE
about 7 ms, so the head stays opt-in on this model.
