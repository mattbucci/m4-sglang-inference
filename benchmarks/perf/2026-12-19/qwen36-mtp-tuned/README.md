# qwen36's draft policy tuned for short agent turns, against two fixed drafts: not taken

The first `qwen36_moe_policy` (`../qwen36-mtp-adaptive/`) drafted little on replayed omp turns: 1.30 tokens a
forward with thinking off and 1.49 with it on. This arm changed three things:
- **A 16K row** in the table, from the omp turns' forward costs at one and two fixed drafts (11.1 / 18.8 /
  24.6 ms).
- **A prior** of eight pseudo-trials instead of four.
- **A probe** every 8 undrafted steps instead of 16.

It ran against two fixed drafts. Arms: tuned, two drafts, tuned, two drafts; lazy drafts in every arm,
undrafted steps chained in the tuned arms; display asleep.

The six-prompt mix, decode tok/s:

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| tuned1 | 111.1 | 130.9 | 101.0 | 117.2 | 115.1 |
| k2a | 104.9 | 131.9 | 94.6 | 125.7 | 114.3 |
| tuned2 | 111.3 | 131.7 | 103.8 | 121.8 | 117.1 |
| k2b | 104.4 | 131.6 | 97.4 | 123.3 | 116.7 |

`decode_ab.py`, ms a token (`compare.md`):

| Prompt tokens | tuned1 | k2a | tuned2 | k2b |
|--:|--:|--:|--:|--:|
| 479 | 7.60 | 7.37 | 7.45 | 7.46 |
| 3,799 | 7.95 | 7.86 | 8.02 | 7.92 |
| 7,583 | 7.99 | 8.07 | 8.07 | 8.02 |
| 30,391 | 12.98 | 13.34 | 12.96 | 13.52 |

One omp turn per archived qwen36 session, decode tok/s median:

| Arm | Thinking off | tokens a forward | Thinking on | tokens a forward |
|---|--:|--:|--:|--:|
| tuned1 | 94.4 | 1.57 | 91.2 | 1.75 |
| k2a | 92.5 | 2.20 | 95.2 | 2.32 |
| tuned2 | 94.4 | 1.57 | 91.9 | 1.75 |
| k2b | 93.8 | 2.20 | 95.8 | 2.32 |

The tuning drafts more on omp turns and is no faster there than the first policy (94.5 / 93.3 and 91.7 / 91.3).
At 30K it keeps drafting on a text the head drafts badly. It reads 12.97 ms there, against the first policy's
11.33 / 11.46 and 12.8 ms without the head.

Two fixed drafts are about 4 % faster than either policy on thinking-on omp turns, and they lose at 30K. The
same arm read 97.2 / 93.6 tok/s in `../qwen36-mtp-lazy/` and 92.5 to 95.8 here, so these turns move 3 to 5 %
between runs. The first policy ships (patch 095).

## Files

`ab.sh`, `mix-*.json`, `<arm>.json`, `<arm>.out`, `<arm>-<off|on>.json`, `compare.md`, `ab.out`. Logs stay on
the rig.
