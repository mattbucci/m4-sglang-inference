# Flint int4 at depth: served decode by block count of the one-row attention kernel (issue #26)

`RecursiveSI/flint-int4` on the recipe of the published comparison (`docs/flint.md`): one slot, radix cache
off, `CTX=131136 MEM_FRAC=0.5`, one cold request per depth, 256 sampled tokens, the display asleep and the
GPU idle before every boot (`scripts/bench/quiet_gpu.sh`). SGLang v1.0.0 with the patch series through 085.
Decode tok/s; every cell is one boot.

## 1. The shipped rule against MLX's own count (`deep.sh`, four boots, ABBA)

Patch 073 asked for 192 blocks from 32,768 keys at every depth (`SGLANG_MLX_SDPA_BLOCK_LADDER`, on in the
`flint` preset).

| Prompt tokens | Ladder on (192 blocks) | Ladder off (MLX: 512, 512, 1,024) | Ladder on |
|---:|---:|---:|---:|
| 1,035 | 102.9 / 102.4 | 103.0 / 102.4 | level |
| 32,811 | 72.1 / 72.2 | 70.0 / 70.6 | +2.7 % |
| 64,993 | 55.2 / 55.7 | 55.4 / 55.2 | level |
| 129,873 | 35.2 / 35.0 | 36.6 / 36.5 | **-4.2 %** |

A probe of the kernel alone had put 192 blocks 5 to 9 % ahead at every depth to 131K keys
(`../../2026-11-30/flint-deep-attention/`). Served, it is behind at 130K.

## 2. Fixed counts set before launch (`pins.sh`, one boot each; `MLX_SDPA_BLOCKS` is then a pin and the ladder is off)

| Blocks | 32,811 | 64,993 | 129,873 |
|---:|---:|---:|---:|
| 192 (the ladder of section 1) | 72.2 | 55.5 | 35.1 |
| 256 | 70.9 | 55.0 | 36.8 |
| 384 | 71.6 | 55.3 | 37.6 |
| 512 | 71.5 | 55.0 | 37.5 |
| 768 | 69.7 | 53.5 | 38.1 |
| MLX's own | 70.3 | 55.3 | 36.6 |

The best count grows with depth, about 170 keys a block. Patch 073 now asks for that: 64 blocks for each
10,880 keys between 32,768 and 196,608 keys, never under 192 or over MLX's 1,024 (192 at 33K, 384 at 65K,
768 at 130K).

## 3. The new rule against MLX's own count (`validate.sh`, four boots, ABBA)

| Prompt tokens | Ladder on (384, then 768 blocks) | Ladder off |
|---:|---:|---:|
| 64,993 | 55.9 / 54.7 | 55.3 / 55.5 |
| 129,873 | 36.7 / 36.9 | 36.6 / 36.7 |

Level at both depths: the 4 % loss at 130K is gone and the 2.7 % at 33K stays (192 blocks there, as in
section 1). The serve logs show the counts in force (`SDPA block ladder: 129874 keys -> 768 blocks`).

## What is not explained

A count pinned before launch reads above the same count set by the ladder at 130K: 768 blocks 38.1 pinned
and 36.7 / 36.9 from the ladder; 384 and 512 pinned 37.5 where MLX's own count gives 36.6 in four boots
within 0.2. The pins are single boots, but the gap is ten times the boot-to-boot scatter of the unpinned
arms. A pin is in force during prefill as well; whether that is the difference is not tested.

## Against the published engines at 128K

This stack 36.7 tok/s, Kapitsa 45.7, rec 35.2 (`docs/flint.md`). The ceiling at this depth is 47
(`docs/performance-ceiling.md`): the step takes 27.3 ms against 20.2 ms of bytes, of which about 3.5 ms is
the fixed cost a step carries at every depth (issue #25) and the rest sits in the attention read.

`driver.txt`, `pins.txt`, `validate.txt` (driver output), one JSON per boot, `logs/` (serve logs).
