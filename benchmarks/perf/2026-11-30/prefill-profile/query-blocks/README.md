# Causal query blocks: exact, faster in isolation, no served gain (issue #27)

Idea: a prefill chunk of Q rows at depth d computes a Q x (d + Q) score
matrix and masks half of its last Q columns. Splitting the queries into
blocks that each read only the keys through their last row skips that work.

In isolation (`../sdpa_query_blocks.py`, qwen36's attention shape, 4,096
rows): 96.0 -> 77.2 ms at depth 4,096 and 405 -> 390 ms at depth 28,672 with
512-row blocks, bit-identical output. At depth 0 MLX's square causal path
already takes 28 ms.

Served on `qwen36` (`causal_query_blocks.py` installed in the runner, four
boots in the order off, on, on, off; cold time to first token in seconds,
`cold_ttft.py`):

| Prompt tokens | off | on | on | off |
|---:|---:|---:|---:|---:|
| 7,497 | 9.62 | 8.88 | 9.00 | 9.01 |
| 14,801 | 21.18 | 20.27 | 19.80 | 20.28 |
| 26,102 | 45.03 | 41.33 | 40.09 | 41.19 |
| 7,504 | 9.80 | 9.26 | 9.19 | 8.98 |
| 14,944 | 22.91 | 20.10 | 20.68 | 20.39 |
| 25,916 | 43.62 | 39.49 | 40.11 | 39.09 |

Greedy text identical on every row across the four boots. The two off boots
differ from each other by up to 12 %, more than either differs from the on
boots, and the second off boot matches the on boots. The expected gain was
about 0.2 s per 4,096-token chunk (3 %). Not shipped; the module and its unit
test (15/15) are kept here.
