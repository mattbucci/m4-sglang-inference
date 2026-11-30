# inkling2 draft count on prose and code, greedy and sampled (issue #50), 2026-11-29

`scripts/bench/draft_mix_decode.py --repeats 2` (three prose and three code prompts, 200 tokens each,
once greedy and once with no sampling fields) on the `inkling2` preset, one request at a time. tok/s.

| Arm | greedy prose | greedy code | sampled prose | sampled code |
|---|---|---|---|---|
| no draft (`DSPARK_DRAFT=`) | 32.3 | 32.9 | 32.0 | 32.1 |
| 1 draft | 37.2 | 40.0 | 34.1 | 38.0 |
| 2 drafts | 42.0 | 46.6 | 35.3 | 42.8 |
| 3 drafts (preset) | 41.3 | 47.7 | 35.8 | 43.0 |
| adaptive, up to 6 (`SGLANG_MLX_DSPARK_ADAPTIVE=1`) | 42.5 | 47.3 | 35.4 | 43.4 |

Two drafts, three drafts and the adaptive count are within 3 % of each other in every cell. Sampling
takes the draft's gain on prose from 28 % to 12 % and on code from 45 % to 34 %.
