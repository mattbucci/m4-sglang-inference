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

## Fidelity on Flint's real cache (`fidelity.py`, `fidelity.txt`)

RecursiveSI/flint-int4, repo source as text: 512 teacher-forced tokens over a prefilled cache whose
full-attention prompt rows are rounded. KL in nats against the unrounded float32 cache, top-1 agreement in
brackets:

| arm | 16K, text 1 | 16K, text 2 | 64K, text 1 | 64K, text 2 | 120K, text 1 | mean NLL change |
|---|--:|--:|--:|--:|--:|--:|
| bf16 | 0.101 (92 %) | 0.808 (75 %) | 0.096 (93 %) | 0.346 (86 %) | 0.023 (98 %) | -0.004 |
| grid | 0.078 (94 %) | 0.420 (77 %) | 0.072 (95 %) | 0.269 (89 %) | 0.000 (100 %) | -0.003 |
| k8chan | 0.070 (95 %) | 0.509 (80 %) | 0.056 (96 %) | 0.209 (90 %) | 0.015 (99 %) | +0.010 |
| k8first | 0.099 (94 %) | 0.551 (76 %) | 0.067 (94 %) | 0.354 (89 %) | 0.009 (98 %) | -0.000 |
| k8row | 0.076 (95 %) | 0.434 (81 %) | 0.061 (95 %) | 0.127 (91 %) | 0.006 (99 %) | +0.002 |
| kv8g64 | 0.103 (94 %) | 0.584 (78 %) | 0.071 (94 %) | 0.305 (88 %) | 0.014 (98 %) | +0.007 |
| k4g64 | 0.327 (89 %) | 1.402 (66 %) | 0.177 (91 %) | 0.652 (82 %) | 0.044 (96 %) | -0.004 |

bf16 (the cache as served) and grid (768-token prefill chunks) are the rounding noise the model already has.
The grid control reads exactly 0 at 120K, where both chunk sizes divide the prompt; at the other depths its
last chunk is 256 tokens. So at 120K only bf16 is a control.

Every 8-bit arm is at or near bf16's own distance, on both sides of it, and 4-bit keys are 1.7 to 3.2 times
further out, so the test can see damage. `k8first` is the one a server can run (its scales are fixed after
1,024 tokens; up to 0.5 % of the later keys of the worst layer clip): KL level with bf16 or under it in four
cells and 3 % over in one. This is five cells of 512 tokens, enough to build on and not a quality gate.

The int4 checkpoint's `config.json` asks for an 8-bit cache itself (`kv_key_bits: 8`, `kv_value_bits: 8`,
`kv_group_size: 64`); mlx-lm reads none of these fields.

## Served (`served/deep.sh`, `served/deep.out`), first half

Change 103 (`SGLANG_MLX_INT8_KEYS`), RecursiveSI/flint-int4, one cold request a depth, 256 sampled tokens,
one boot an arm. The driver was stopped after two of its four boots (production was needed), so there are no
repeats yet. Decode tok/s:

| prompt tokens | off | on | |
|--:|--:|--:|--:|
| 1,035 (control, below the kernel's range) | 110.1 | 110.4 | 0 % |
| 32,811 | 76.1 | 77.8 | +2 % |
| 64,993 | 58.0 | 63.9 | +10 % |
| 129,873 | 38.4 | 41.6 | +8 % |

Someone was back at the machine at the end of the second boot (display awake), so its 129,873 point may read low.
Open: the two mirrored boots, then the preset's gates with the switch on.
