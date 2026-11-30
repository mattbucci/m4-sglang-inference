# Qwen3.8-27B with the RedHat DSpark draft (issue #29), 2026-11-29

`mlx-community/Qwen3.8-27B-4bit` on the `qwen36-27b` preset, draft
`RedHatAI/Qwen3.8-27B-speculator.dspark` (patches 061, 062, 065). One request, `MAX_RUNNING=1`
unless noted; `scripts/bench/dspark_depth_decode.py` (256 greedy tokens on repo text) and
`scripts/bench/draft_mix_decode.py` (three prose and three code prompts, 200 tokens each).

## Drafts per step, 1K prompt, greedy

| Drafts | Replay on a miss (`replay-k*.json`) | Per-row states (`rowstates-k*.json`) | Kept rows recomputed (`k*.json`, patch 065) | ms per step | Tokens per step |
|---|---|---|---|---|---|
| 0 (plain) | 14.7 | | | 68 | 1 |
| 1 | 20.1 | 19.1 | | 96 | 1.85 |
| 2 | 22.5 | 22.7 | **26.1** | 98 | 2.55 |
| 3 | 17.9 | 22.6 | 24.1 | 126 | 3.04 |
| 4 | | 23.2 | 23.6 | 146 | 3.45 |
| 5 | | 19.4 | 18.2 | 194 | 3.54 |
| 6 | | 17.0 | 17.2 | 228 | 3.92 |
| 8 | 14.7 | 15.0 | 15.6 | 269 | 4.18 |

tok/s; ms per step and tokens per step from the last column's runs (the one-draft row from the
per-row-state run). With replay a miss restarts the forward and the next one feeds the kept rows again
(225 rows replayed for 255 tokens at eight drafts). The per-row-state version used mlx-vlm's sink as
it ships: 1.4 GB of states written per nine-row forward.

## As it loads by default (two drafts)

| | 1K | 27.5K |
|---|---|---|
| plain (`plain.json`) | 14.7 | 13.3 |
| draft (`default.json`) | 26.2 | 22.4 |

Gates on the draft (`gate-*.txt`): validator 3/3, thinking VERIFIED, codegen STRONG, defaults 8/8.
Four drafts with per-row states (`rowstates-default.json`, `gates-rowstates/`): 22.4 / 19.0, same gates.

## Prose and code, greedy and the checkpoint's sampling defaults (`mix-*.json`)

| Arm | greedy prose | greedy code | sampled prose | sampled code |
|---|---|---|---|---|
| plain | 14.3 | 13.9 | 14.0 | 14.2 |
| 2 drafts | 21.3 | 28.0 | 20.2 | 28.2 |
| 4 drafts | 18.3 | 30.2 | 16.1 | 26.0 |
| adaptive, up to 6 | 21.6 | 28.6 | 19.4 | 26.2 |

Qwopus3.8-27B-Coder-Flash with the same draft (`qwopus-mix-*.json`): plain 14.3 / 14.1 / 14.1 / 14.2,
two drafts 20.3 / 26.6 / 19.3 / 27.1. Its gates through the launch default (`qwopus-preset/`):
validator 3/3, thinking VERIFIED, codegen STRONG, defaults 8/8, vision STRONG.

## Launch as shipped (four slots, radix cache; `preset/`)

| Streams | draft, per stream / total | no draft (`DSPARK_DRAFT=`) |
|---|---|---|
| 1 | 23.3 / 23.3 | 14.5 / 14.5 |
| 2 | 13.1 / 26.3 | 13.2 / 26.5 |
| 4 | 9.2 / 36.7 | 9.3 / 37.3 |

Vision STRONG, video STRONG, codegen STRONG, thinking under load PASS. Three conversations of 3K tokens
taking turns: first token 26.6 s opening, 0.65 s on follow-ups, code words right.
