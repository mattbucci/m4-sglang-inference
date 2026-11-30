# Grouped query heads sharing key loads on Gemma 4 (issue #26, patch 069), 2026-11-30

## One full-attention visit, gemma4-31b shape (32 query heads on 4 KV heads, width 512), raw MLX

| Keys | MLX kernel | shared loads (2 heads per simdgroup) | bytes used per second |
|---|---|---|---|
| 1,100 | 0.58 ms | 0.24 ms | 38 GB/s |
| 8,192 | 2.80 ms | 0.61 to 0.69 ms | 97 to 111 GB/s |
| 29,400 | 9.52 ms | 1.63 to 1.68 ms | 143 GB/s |

MLX's kernel moves the same keys and values once per query head: 9.52 ms at 29,400 keys is 1.9 GB at
about 200 GB/s for 241 MB of state. Four heads per simdgroup read 4.1 ms and eight 15.5 ms at 29,400
keys (the registers of a 512-wide head run out). Three verify rows: 13.1 ms on MLX's masked path, 3.85
ms here; five rows 13.7 and 6.2 ms. Outputs are bit-equal to MLX's kernel run row by row.
At 16 heads on 2 KV heads (the 26B): 4.53 → 0.90 ms at 29,400 keys. Not taken where it loses: 2-way
groups of 256-wide heads over a 1,024-key window (0.17 ms on MLX, 0.61 here) and 8-way groups of
256-wide heads (Qwen3.6-35B-A3B: 0.84 against 0.94).

## Served, 256 greedy tokens on repo text (`dspark_depth_decode.py`), one request, tok/s

| gemma4-31b (`gemma4-31b/`) | 1.1K | 7.6K | 29.4K |
|---|---|---|---|
| plain, MLX kernel (`stock-plain.json`; 29.4K from 2026-11-29) | 11.7 | 9.4 | 5.7 |
| plain, shared loads (`plain.json`) | 12.1 | 11.7 | 10.4 |
| draft, MLX kernel (2026-11-29) | 23.6 | | 9.5 |
| draft, shared loads (`draft.json`) | 24.6 | 19.8 | 16.3 |

| gemma4, 26B-A4B (`gemma4-26b/`) | 1.1K | 7.6K | 29.4K |
|---|---|---|---|
| plain, MLX kernel (`stock-plain.json`) | 56.0 | 43.9 | 25.3 |
| plain, shared loads (`plain.json`) | 59.1 | 56.6 | 49.3 |
| draft, MLX kernel (`stock-draft.json`) | 66.1 | 51.2 | 26.5 |
| draft, shared loads (`draft.json`) | 69.1 | 64.4 | 52.0 |

The draft rows with shared loads include the assistant's own full-attention layer on the kernel (the
target's rows only: 23.9 / 18.1 / 14.7 on gemma4-31b).

## Gates on the presets as shipped (`gates-*/`)

gemma4-31b: validator 3/3, thinking VERIFIED, vision / video / codegen STRONG, defaults 8/8, follow-up
turns 0.85 s, streams 27.9 / 23.5 / 30.7 tok/s total at 1 / 2 / 4. gemma4: validator 3/3, thinking
VERIFIED, vision and codegen STRONG, video PARTIAL (as before), defaults 8/8, follow-up turns 0.20 s,
streams 75.9 / 90.7 / 110.3 (180-word prompts, below the kernel's 1,024-key floor).

## Steps shared by several requests (patch 070; `streams/`), total tok/s, no draft

| gemma4, about 8K context | 1 | 2 | 4 | 8 streams |
|---|---|---|---|---|
| MLX kernel (padded, masked) | 44.2 | 51.7 | 57.7 | 64.8 |
| shared loads, one launch per request | 54.6 | 71.2 | 82.7 | 99.5 |

| gemma4-31b, about 4K context | 1 | 2 | 4 streams |
|---|---|---|---|
| MLX kernel | 10.7 | 15.3 | 18.4 |
| shared loads | 11.7 | 18.2 | 23.4 |

Three conversations of 8K tokens sent at once on gemma4 (`gemma4-sessions-concurrent.json`): code words
right, follow-up first token 0.52 s.
