# qwen36's MTP head with an adaptive draft count: the first table

`qwen36_moe_policy` (patch 095) prices a step at 0, 1 and 2 drafts from `../qwen36-mtp-lazy/`'s forward
costs at 479 / 3.8K / 7.6K / 30K tokens. It drafts what pays at the request's depth and acceptance. The
server ran with lazy drafts, and undrafted steps chained (`SGLANG_MLX_LOOKUP_CHAIN=1`). Arms: no head,
adaptive, adaptive, no head; display asleep.

The six-prompt mix, decode tok/s:

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| plain1 | 100.8 | 100.8 | 98.1 | 98.2 | 99.5 |
| ad1 | 112.9 | 132.7 | 105.4 | 120.2 | 117.8 |
| ad2 | 112.0 | 131.9 | 102.5 | 123.9 | 117.6 |
| plain2 | 100.9 | 101.2 | 98.3 | 98.4 | 99.7 |

`decode_ab.py`, ms a token (`compare.md`):

| Prompt tokens | plain1 | ad1 | ad2 | plain2 |
|--:|--:|--:|--:|--:|
| 479 | 9.91 | 8.05 | 7.91 | 9.87 |
| 3,799 | 10.31 | 7.79 | 7.73 | 10.23 |
| 7,583 | 10.66 | 8.14 | 7.94 | 10.63 |
| 30,391 | 12.90 | 11.33 | 11.46 | 12.79 |

One omp turn per archived qwen36 session (11K to 21K prompt tokens), decode tok/s median:

| Arm | Thinking off | tokens a forward | Thinking on | tokens a forward |
|---|--:|--:|--:|--:|
| plain1 | 90.3 | 1.00 | 88.7 | 1.00 |
| ad1 | 94.5 | 1.30 | 91.7 | 1.49 |
| ad2 | 93.3 | 1.30 | 91.3 | 1.49 |
| plain2 | 90.7 | 1.00 | 88.6 | 1.00 |

Against no head:

| Workload | Gain |
|---|--:|
| The mix | +18 % |
| `decode_ab` up to 8K | +23 to 34 % |
| `decode_ab` at 30K | +13 % |

At 30K one fixed draft gains 4.5 % and two lose 2.8 % (`../qwen36-mtp-lazy/`).

On omp turns the policy drafts little: 1.30 tokens a forward against 2.24 at two fixed drafts. It gains 3.9 %
with thinking off and 3.2 % with thinking on, where two fixed drafts gain 7.3 % and 4.2 %. These turns sit
between the table's 7.6K and 30K rows, whose interpolation overprices a drafting forward there:
- **The 30K row:** measured on one random-word text with poor acceptance.
- **The prior:** a turn is a few hundred tokens at most, and the prior's four pseudo-trials let early misses
  stop the draft until the next probe 16 steps on.

`../qwen36-mtp-tuned/` measures a table with a 16K row from the omp turns, a heavier prior and more frequent
probes.

## Files

`ab.sh`, `mix-*.json`, `<arm>.json`, `<arm>.out`, `<arm>-<off|on>.json`, `compare.md`, `ab.out`. Logs stay on
the rig.
