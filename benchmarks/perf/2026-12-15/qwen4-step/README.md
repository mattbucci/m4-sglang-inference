# Qwen4 decode step census: where 16.7 ms goes against 7.8 ms of weight reads (issue #25)

`mlx-community/Qwen4-35B-A3B-4bit` loaded as the runner loads it (mlx-lm's `qwen4_exp` model, mlx-lm
ml-explore/mlx-lm#2141), no server, the display asleep: `scripts/bench/mlx_decode_census.py --model
mlx-community/Qwen4-35B-A3B-4bit --depths 24,8192` in the `sglang-100-qwen4` env
(`census-qwen4-stock.json`, `.txt`). 96 greedy steps per loop.

| | 24 tokens | 8,192 tokens |
|---|---:|---:|
| Step, pipelined (build the next step while this one runs) | 16.73 ms (59.8 tok/s) | 18.66 ms (53.6 tok/s) |
| Step, built then awaited | 19.68 ms | 21.80 ms |
| Graph build on the host | 2.54 ms | 2.82 ms |
| Primitives in one step's graph | 5,981 | 6,671 |
| GPU busy while stepping | 80 % | 83 % |

A token reads 1.90 GB of weights (`benchmarks/checkpoint-costs.json`), 7.8 ms at the bus rate, so more than
half of the step is not weight traffic. qwen36, the same family one generation back, runs a folded step of
10.2 ms on about 1,850 primitives.

## Cost by module family (step time with the family replaced by a pass-through)

| Family | Modules | 24 tokens | 8,192 tokens |
|---|---:|---:|---:|
| MoE block, whole | 40 | 6.11 ms | 6.47 ms |
| of which routed experts (`switch_mlp`) | 40 | 3.08 | 3.13 |
| of which router logits (`gate`) | 40 | 0.65 | 0.89 |
| of which shared expert | 40 | 0.24 | 0.17 |
| GatedDeltaNet (`linear_attn`) | 30 | 4.36 | 4.61 |
| Hyper-connections (`GatedResidual`, two a layer) | 80 | 3.67 | 3.99 |
| Sparse attention (`self_attn`) | 10 | 1.42 | 3.11 |
| PLE n-gram embedding | 1 | 0.76 | 0.69 |
| Embedding, final mixer, head, loop | | 1.54 | 1.52 |

- **Hyper-connections cost 3.7 ms and read almost nothing.** Qwen4 carries four residual streams (an
  8,192-wide state); before the mixer and before the MoE of every layer a `GatedResidual` normalises the
  streams, mixes them through a 260-row and a 256-row matmul and gates the block's output back in: about
  2 MB of weights a module, 46 µs each, 80 times a step.
- **The MoE block spends about 2.1 ms outside its matmuls**: the routing chain (`argpartition`,
  `take_along_axis`, `softmax`) and the combine (`multiply`, `sum`, the shared expert's sigmoid gate),
  which `moe/fused_router.py` already does in two launches for the Qwen3.5 and Qwen3 block shapes.
- **GatedDeltaNet is 4.4 ms on 30 layers**, against 3.7 ms for qwen36's 30 after its front was folded
  (`gated_delta_front.py`); the Qwen4 class is mlx-lm's, which the fold does not cover.
- The one PLE layer costs 0.76 ms.

Primitives by type at 24 tokens: Broadcast 812, Reshape 735, Multiply 642, QuantizedMatmul 525, Slice 303,
ExpandDims 274, Sigmoid 272, AsType 272, Squeeze 253, RMSNorm 204, Divide 162, Sum 132, Add 122, GatherQMM 120.
