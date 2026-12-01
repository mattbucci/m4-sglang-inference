# Flint deep decode: block count of the one-row attention kernel (issue #26, patch 073)

Flint's 13 full-attention layers: 32 query heads on 4 KV heads of width 128.

- `gqa8_visit.py` / `gqa8-visit.json`: MLX's kernel reads the layer's keys and
  values at 149 / 142 / 173 GB/s at 32K / 65K / 131K keys. The shared-load
  kernel of patch 069 is slower at this width (124 to 129 GB/s at 131K with two
  or four heads per group, 40 with eight), so it stays limited to 512-wide heads.
- `gqa8_blocks.py`, `gqa8_blocks_fine.py` / `gqa8-blocks-fine.json`: ms per
  visit by `MLX_SDPA_BLOCKS`, 13 visits evaluated one at a time, arms
  interleaved over three rounds. 128 to 256 blocks beat MLX's count by 5 to 9 %
  from 16K to 131K keys; 384 is best at 262K.
- `qwen36-shape-blocks-fine.json`: the same sweep at 16 heads on 2 of width
  256. MLX's count is best or within 2 % of best; 192 blocks is 1.9x slower at
  98K and 3.4x at 262K.
- `flint_decode_blocks.py` / `flint-oQ8e-decode-blocks.json`: raw MLX decode of
  `flint-oQ8e`, one prefill per depth, 96-step pipelined segments, four rounds.
  Stock / 192 blocks: 54.7 / 54.0 tok/s at 16K, 43.8 / 45.1 at 49K, 33.8 / 34.7
  at 98K. 128 blocks is slower than stock at 98K (32.5).
- `served-*.json`: the `flint` preset (`CTX=65536 MAX_RUNNING=1
  MAX_TOTAL_TOKENS=65536 MEM_FRAC=0.4`), one cold 45,632-token request and its
  repeat per boot, 384 sampled tokens. Decode tok/s, cold / repeat:

| Boot | Ladder | Cold | Repeat |
|---|---|---:|---:|
| 1 | on | 47.49 | 48.49 |
| 2 | off | 46.77 | 47.68 |
| 3 | off | 47.41 | 47.54 |
| 4 | on | 47.89 | 48.44 |

  Means 48.08 on, 47.35 off (1.5 %). Validator 3/3 on boot 1; no tracebacks.

Not measured: served decode past 49K, `RecursiveSI/flint-int4` (not on disk),
the display state during the served boots.
