# Flint's deep decode attention against the bus (issue #26)

`visit_bench.py` runs one decode query against Flint's full-attention cache (32 query heads on 4 KV heads of
128) in raw MLX on synthetic tensors. Each step makes 13 independent visits, as Flint's 13 full-attention
layers do. The bus time is the visits' key and value bytes over the 243 GB/s read rate
(`benchmarks/perf/2026-11-13/ceiling/`). Display asleep.

The arms:
- **MLX's SDPA,** at the block count patch 073 asks for.
- **Patch 069's shared-load kernel** (`gqa_shared_attention.shared_rows_attention`), carrying 2, 4 or 8 query
  heads a simdgroup over one load of each key. Its head-width floor (512) was lifted for the run.

Ms for 13 visits (`visit.json`):

| Keys | Bus time | MLX's SDPA | Shared, 2 heads | Shared, 4 | Shared, 8 |
|--:|--:|--:|--:|--:|--:|
| 32,768 | 3.59 | 4.49 (80 %) | 6.57 | 6.32 | 20.09 |
| 65,536 | 7.18 | 8.56 (84 %) | 12.70 | 12.34 | 39.30 |
| 131,072 | 14.36 | 16.92 (85 %) | 25.15 | 24.24 | 81.44 |

On 128-wide heads, MLX's kernel reads the cache at 80 to 85 % of the bus rate. Shared loads, which took Gemma 4's
512-wide heads from 25 GB/s to near the bus, are 1.4 to 4.8 times slower here. All arms agree to within
6.1e-5.

At 128K, Flint int4's step is 27 ms against 20.2 ms of bytes. Its attention read leaves about 2.5 ms to the
bus. The rest of the difference is in the weights, where small quantized matvecs read below the bus rate
(`docs/performance-ceiling.md`).
