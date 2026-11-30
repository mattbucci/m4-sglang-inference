# gemma4-31b with Google's assistant draft (issue #29, patch 066), 2026-11-29

`mlx-community/gemma-4-31b-it-mxfp4` with `google/gemma-4-31B-it-assistant` (0.9 GB, bf16). The draft
proposes, the target verifies in one forward; a wrong draft's rows are cut from the caches.

## Drafts per step, one request (`mix-*.json`, `scripts/bench/draft_mix_decode.py`), tok/s

| Arm | greedy prose | greedy code | sampled prose | sampled code |
|---|---|---|---|---|
| plain | 12.5 | 12.2 | 12.7 | 12.7 |
| 1 draft | 20.2 | 21.5 | 20.0 | 22.8 |
| 2 drafts (default) | 21.2 | 22.5 | 18.4 | 23.5 |
| 3 drafts | 19.6 | 23.2 | 18.7 | 23.7 |
| 4 drafts | 16.7 | 21.7 | 14.6 | 22.0 |
| 6 drafts | 11.4 | 16.0 | 11.0 | 16.9 |

## The preset as shipped (four slots, radix cache; `preset/`)

256 greedy tokens on repo text (`dspark_depth_decode.py`):

| | 1.1K | 29.4K |
|---|---|---|
| no draft (`depth-plain.json`) | 11.7 | 5.7 |
| draft (`depth.json`) | 23.6 | 9.5 |

| Streams | draft, per stream / total | no draft |
|---|---|---|
| 1 | 26.1 / 26.1 | 12.5 / 12.5 |
| 2 | 11.5 / 23.1 | 11.6 / 23.1 |
| 4 | 7.3 / 29.0 | 7.4 / 29.5 |

Gates with the draft: validator 3/3, thinking VERIFIED, vision STRONG, video STRONG, codegen STRONG,
defaults 8/8. Three conversations of 3K tokens taking turns: first token 24.6 s opening, 0.85 s on
follow-ups, code words right. Wired memory after the run: 31.7 GB.
