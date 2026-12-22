# Flint's deep attention: fewer bytes and fewer operations a key (#26)

2026-12-21, M4 Pro 64 GB, raw MLX on synthetic tensors, display asleep: one decode query against Flint's
full-attention cache (32 query heads on 4 KV heads of 128), 13 independent visits a step, median of 9.
Kernel times only: nothing here was served, and no real keys were quantized.

The probe kernel copies the layout of MLX's `sdpa_vector_2pass_1` (`visit_int8.py`); over bf16 rows its best
setting is level with MLX's (16.8 to 16.9 ms against 17.0 at 131K).

## What was tried, 131,072 keys (ms for 13 visits; MLX 17.0, bus time of the bf16 bytes 14.4)

| arm | bytes | best ms | |
|---|--:|--:|---|
| int8 keys and values, `float4(char4)` (`visit_int8.py`) | half | 24.2 | the conversion costs more than the bytes save |
| int8, `unpack_snorm4x8_to_half` (`visit_unpack.py`) | half | 16.8 | cheap conversion, level with MLX |
| int8 keys, bf16 values, `unpack_snorm4x8_to_float` | 3/4 | 16.0 | |
| the maximum moved only when passed by 30, behind a branch (`visit_lazy.py`) | any | 18.5 | the branch costs more than the rescales |
| bf16, one rescale a group of keys (`visit_group.py`) | all | 16.5 | |
| int8, one rescale a group | half | 14.4 | |
| int8 keys, bf16 values, one rescale a group | 3/4 | 13.5 | |

So the visit sits against two limits at once. On bf16 rows fewer operations gain 1 to 3 % (the bytes hold
it); at half the bytes the loop's arithmetic holds it. Only both together pay.

Single runs, each arm timed on its own; the 131K figures move by up to 15 % between runs (13.5 and 15.6 ms
for the last row), so the sizes come from the next section.

## Interleaved (`visit_rounds.py`, `visit-rounds.txt`)

Every round times each arm once in a random order, 9 rounds on each of 5 fresh allocations, int8 keys with
bf16 values and one rescale a group of 8 against MLX's kernel, median ms:

| keys | MLX | int8 keys | blocks | | range of the 5 allocations' medians, MLX / int8 keys |
|--:|--:|--:|--:|--:|--:|
| 32,768 | 4.61 | 4.12 | 128 | -11 % | 4.45 to 4.76 / 4.08 to 5.02 |
| 65,536 | 8.63 | 7.17 | 128 | -17 % | 8.61 to 8.98 / 7.15 to 8.07 |
| 131,072 | 18.20 | 15.54 | 192 | -15 % | 17.53 to 18.37 / 14.82 to 15.82 |

It is ahead on every allocation at 65K and 131K, and on 3 of 5 at 32K. int8 values as well are slower than
int8 keys alone at every depth.

## What it would take

About 2.7 ms of a 26.2 ms step at 128K, 10 %, if it holds when served. Open, in order:
1. Fidelity: 8-bit keys with one scale a channel on Flint's real cache (score error, then teacher-forced KL).
   Scales have to be fixed before the later keys exist.
2. Only then a cache that holds int8 keys beside or in place of the bf16 ones, and learned sinks in the kernel.
