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

## The best arm by depth (int8 keys, bf16 values, one rescale a group of 8)

| keys | MLX | this arm | blocks | |
|--:|--:|--:|--:|--:|
| 32,768 | 4.46 | 3.82 | 64 | -14 % |
| 65,536 | 8.61 | 7.12 | 128 | -17 % |
| 131,072 | 17.0 | 13.5 | 192 | -21 % |
| 131,072, second run | 17.0, 17.9 at its end | 15.6 | 192 | -8 to -13 % |

The 131K point is not settled: the second run (`visit-group-blocks.txt`) reads the same setting 15 % slower,
and MLX's own arm drifted 5 % within it. It needs interleaved repeats before a size is quoted.
The bf16 arms fall off below 384 blocks at 131K (27 to 47 ms); the int8 ones do so later.

## What it would take

1.4 to 3.5 ms of a 26.2 ms step at 128K, 5 to 13 %, if it holds when served. Open, in order:
1. Interleaved repeats at 131K, blocks 192 to 768.
2. Fidelity: 8-bit keys with one scale a channel on Flint's real cache (score error, then teacher-forced KL).
   Scales have to be fixed before the later keys exist.
3. Only then a cache that holds int8 keys beside or in place of the bf16 ones, and learned sinks in the kernel.
