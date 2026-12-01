# Why a prefix-cache hit is not bit-exact with a cold prefill (issue #41)

Raw MLX, no model: random weights, `nn.QuantizedLinear` (group 64) on bf16
inputs, compared bit for bit against the same rows inside a larger batch.

| Finding | Receipt |
|---|---|
| Quantized matmul picks its kernel by row count: below a threshold about 96 % of outputs differ from the large-batch result, above it none do | `row_count_thresholds.txt` |
| The threshold moves with the layer: 129 rows (2048 -> 2048, 4-bit), 33 (2048 -> 8192 and 5120 -> 5120), 513 (2048 -> 512, 8-bit), 13 (2048 -> 248,320) | same |
| The differences are float32 rounding: median 7e-7 relative on outputs of magnitude 0.46 | measured inline, 30 rows against 2,048 |
| Dense bf16 matmul also varies with row count (21 of 81,920 at one row, none at 1,024) | `row_batching_bits.txt` |
| Scaled-dot-product attention is exact when the queries are chunked (1,024 / 1,000 / 512) | same |
| One layer, 30 / 129 / 513 rows: 1.64 / 1.82 / 4.53 ms | measured inline |

A hit forwards only the tokens after the cached prefix, usually tens of rows;
the cold run computed those rows inside a 1,024 to 8,192-row chunk. The two
land on different matmul kernels in most layers, so they differ in the last
float32 bit, and a few of those survive the cast to bf16.

Making hits exact means forwarding every tail at the largest threshold among
the model's layers (padding to 513 rows or more), on every follow-up turn,
plus the same treatment for the MoE gather and the DeltaNet chunk grid, which
were not measured here.

Not measured: the thresholds on a served checkpoint's own layers, and the
MoE and DeltaNet contributions.
