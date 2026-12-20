# qwen36's GatedDeltaNet on a decode row in one kernel: measured, not taken (issue #25)

qwen36's GatedDeltaNet has Qwen4's geometry: 16 key and 32 value heads of 128, and a conv of four. Its 30
mixers are 4 ms of a 9.9 ms decode step (`../moe-host-delay/`). Patch 031 already folds the front into one
launch: the conv state shift, the depthwise conv, the SiLU and the q / k norms. The gates, mlx-vlm's
delta-rule kernel and the gated RMSNorm remain four launches.

`not-taken-096.patch` (the replay commit `096-mlx-qwen3-5-gdn-kernel`) runs everything between the
projections in one kernel. It is Patch 089's kernel with three changes:
- **Front:** 031's arithmetic.
- **Gated norm:** mlx-vlm's `Qwen3_5RMSNormGated`, with a SiLU gate.
- **Batch:** a batch of decode rows.

Its unit test (`test_qwen3_5_gdn_kernel_unit.py`, run with the patch applied) gives 031's output, conv window
and state bit for bit over eight chained steps, for plain and 4-bit projections, one row and three.

## Raw MLX (`raw.sh`)

One mixer, repeated in one graph (`parts-*.json`): 0.130 ms on 031's path, 0.135 ms through the kernel.

The pipelined step, ABBA (`step-*.json`), ms:

| Depth | 031a | 096a | 096b | 031b |
|--:|--:|--:|--:|--:|
| 512 | 9.69 | 9.70 | 9.71 | 9.74 |
| 8K | 10.60 | 10.44 | 10.58 | 10.62 |
| 32K | 13.08 | 12.99 | 12.99 | 13.02 |

The step does not move. qwen36's step is paced by the GPU, and the four launches the kernel folds cost it
almost nothing. The mixer's time is its projections. On Qwen4, patch 089 paid while that step was paced by
the host.

## Files

`not-taken-096.patch`, `test_qwen3_5_gdn_kernel_unit.py`, `raw.sh`, `raw.out`, `parts-*.json`, `step-*.json`.
`raw.sh`'s `--gdn-kernel` and `qwen3_5_gdn` options existed only with the patch applied.
