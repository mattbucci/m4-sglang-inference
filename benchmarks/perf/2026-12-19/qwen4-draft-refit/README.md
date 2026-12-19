# Qwen4's draft policy with undrafted steps chained: a refit that trades prose for code (issue #69)

With patch 092 an undrafted step costs a plain step: 12.0 ms in the adaptive arm below, where it cost 14.4 ms
unchained. The policy's table (`dspark_policy.QWEN4_STEP_MS`) still prices it at 13.7 ms at 1K. This measures
the fixed draft counts again on patches 088 to 092 and tries a table with the undrafted row at its new cost.
`SGLANG_MLX_QWEN4_STEP_MS` (patch 092) sets the table for an arm.

## Fixed draft counts (`fit.sh`, `fit.py`, `fit.txt`; the qwen4 preset with the Dec 7 MTP head, chain on)

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | ms a forward |
|---|--:|--:|--:|--:|--:|
| No draft (head not loaded) | 84.5 | 84.7 | 82.7 | 83.0 | 11.8 to 12.1 |
| One draft fixed | 74.9 | 87.2 | 71.7 | 85.9 | 21.5 to 21.9 |
| Two drafts fixed | 67.3 | 90.7 | 69.1 | 89.9 | 27.8 to 28.2 |
| Three drafts fixed | 61.0 | 94.3 | 59.2 | 84.5 | 32.8 to 35.5 |
| Adaptive, the shipped table | 77.6 | 91.5 | 76.4 | 92.9 | |

A drafting forward costs about 10 ms more than a plain step. About 5 ms of that is the head's proposal (the
server's lookup lines: "4.9 ms proposing" a drafting forward), and the rest is the verify forward, whose
several rows the one-row kernels of 088 to 091 do not take. After the policy's 2.5 ms a draft, the drafting
rows are 19.2 / 22.9 / 26.0 ms at 1K, as shipped (19.0 / 22.6 / 26.3). Only the undrafted row moved: 13.7 to
11.9 ms, which puts one draft's break-even near 82 % acceptance. The head keeps 58 to 63 % of single drafts on
prose and 88 % on code.

## Shipped table against the refit (`refit.sh`; chain on; shipped, refit, refit, shipped)

The refit sets the undrafted row to 11.9 ms at 1K and 12.7 at 8K and keeps the shipped drafting rows.

The six-prompt mix, decode tok/s:

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| shipped1 | 75.8 | 89.7 | 76.1 | 88.9 | 82.6 |
| refit1 | 82.3 | 88.3 | 79.8 | 83.5 | 83.5 |
| refit2 | 81.3 | 88.4 | 80.5 | 90.3 | 85.1 |
| shipped2 | 77.9 | 90.8 | 77.9 | 88.2 | 83.7 |

One omp turn per archived session (`replay.sh`, `mtp_head_replay.py`, 256 tokens, greedy):

| Arm | Thinking off: tokens a forward | decode tok/s, median | Thinking on: tokens a forward | decode tok/s, median |
|---|--:|--:|--:|--:|
| shipped1 | 2.80 | 104.0 | 2.59 | 99.4 |
| refit1 | 2.34 | 98.9 | 2.15 | 100.2 |
| refit2 | 2.34 | 100.6 | 2.15 | 100.3 |
| shipped2 | 2.80 | 103.9 | 2.59 | 100.4 |

What the refit does:
- **Prose:** +5 % on the mix.
- **The omp lane's default (thinking on):** level.
- **Code on the mix:** −2.5 %.
- **omp turns with thinking off:** −4 %.

On code, acceptance sits just above the new break-even, so the policy stops drafting more often and probes back
only every 16 steps. The shipped table stays: patch 092 turns the chain on and leaves the costs as they are.

The lever under both results is the drafting forward's cost. The head's proposal waits on the host once a draft
(a `.item()` per pick, each over the full 248K-row LM head), and the verify rows take none of the one-row
kernels.

## Files

`fit.sh`, `fit.py`, `fit.txt`, `refit.sh`, `replay.sh`, `<arm>.json` (the mix), `<arm>-<off|on>.json` and
`*.out` (the replay). Logs stay on the rig.
