# Where a Qwen4 drafting forward's time goes (issue #70)

Raw MLX, no server: `mlx-community/Qwen4-35B-A3B-4bit` with the preset's decode kernels (030, 086, 088 to 091),
`MLX_MAX_MB_PER_BUFFER=200`, display asleep. The MTP head (Dec 7, 8-bit) drafts through the server's own
`Qwen4MtpContext`.

## The parts (`qwen4_draft_cost_probe.py`, `probe.json`)

Each part repeated 16 times in one graph, so host time drops out; ms a call:

| Part | 1K | 8K |
|---|--:|--:|
| The head's layer, one row | 0.55 | 0.56 |
| The head's pick (its mixer, the LM head, argmax) | 1.15 | 1.16 |
| The LM head and argmax alone (248,320 rows, 4-bit) | 1.12 | 1.13 |
| The first 32,768 rows of the LM head and argmax | 0.16 | 0.16 |

A draft costs the GPU about 1.7 ms, two thirds of it the LM head. The LM head is the target's own and is not
tied to the embedding.

## Drafting cycles as the server runs them (`probe-submit5.json`)

The head proposes k drafts, the target verifies k + 1 rows, and its picks are read back. Every draft is kept,
so a cycle costs the same whatever the head proposes. Forwards reach the GPU in five parts, as the preset's
`SGLANG_MLX_DECODE_SUBMIT_PARTS=5` (patches 038 and 075). The eager arm waits on the host for each draft
(`propose_stream`, `.item()` a pick). The lazy arm keeps the drafts on the GPU, hands them to it at once, and
builds the verify forward while they run.

| | Propose, eager | Verify | Cycle | Propose, lazy | Verify | Cycle | Saved |
|---|--:|--:|--:|--:|--:|--:|--:|
| k1, 1K | 2.40 | 18.20 | 20.62 | 0.43 | 18.97 | 19.41 | 1.21 |
| k2, 1K | 4.63 | 21.62 | 26.26 | 0.95 | 24.46 | 25.43 | 0.83 |
| k3, 1K | 7.32 | 26.44 | 33.67 | 1.61 | 29.81 | 31.45 | 2.22 |
| k1, 8K | 2.54 | 21.17 | 23.76 | 0.40 | 21.77 | 22.17 | 1.59 |
| k2, 8K | 4.85 | 24.79 | 29.56 | 0.87 | 26.84 | 27.72 | 1.84 |
| k3, 8K | 7.22 | 28.66 | 35.85 | 1.53 | 32.05 | 33.56 | 2.29 |

The served fixed-k forwards (`../qwen4-draft-refit/fit.txt`: 21.5 / 27.8 / 32.8 to 35.5 ms) match the eager arm.
`probe.json` is the same probe without the preset's submission in parts. `overlap-8.json` and `overlap-4.json`
come from an earlier form of the probe that submitted every 8th / 4th layer itself, as patch 038 does: with it the
lazy cycle at 1K is 19.8 / 25.5 / 31.6 ms.

## A verify forward of two to four rows is paced by the host (`qwen4_verify_rows_split.py`, `rows-split*.json`)

At 1K, forwards of R rows, built and read back one at a time (sync), each built while the previous runs
(pipelined), and pipelined with a 4 ms host spin before each build:

| Rows | Sync | Pipelined | + 4 ms spin |
|--:|--:|--:|--:|
| 1 | 15.18 | 12.02 | 12.82 |
| 2 | 21.22 | 17.28 | 20.91 |
| 3 | 25.07 | 20.83 | 23.31 |
| 4 | 28.11 | 24.38 | 26.10 |

One row is paced by the GPU: the spin adds 0.8 ms. Two rows are paced by the host: the spin adds 3.6 ms of 4.
A forward of two or more rows takes about 4,000 primitives, because the one-row kernels of 088 to 091 and the
linear groups do not take it. Turning on the two that are already correct for several rows moves little:

| Pipelined ms | 2 rows | 3 rows | 4 rows |
|---|--:|--:|--:|
| Preset | 17.28 | 20.83 | 24.38 |
| 088's hyper-connection kernels up to 4 rows (`-hc4`) | 16.50 | 20.01 | 24.11 |
| Linear groups up to 4 rows (`-lin4`) | 17.10 | 20.36 | 23.92 |
| Both (`-hc4-lin4`) | 16.41 | 19.66 | 23.60 |

The primitive counts in these files are wrong for the first forward of a shape: the kernels' one-time checks
evaluate part of the graph before it is exported.

## A smaller draft vocabulary (`vocab_cover.py`, `vocab_cover.txt`)

A pick over 32K rows of the LM head costs 0.16 ms instead of 1.12. Of Qwen4's own output in the archived omp
sessions, ranked on half the instances and counted on the other half:
- **The 9,971 tokens the first half used:** cover 92.6 %.
- **The lowest 32K token ids:** cover 94.1 %.
- **The lowest 64K token ids:** cover 98.1 %.

A token outside the subset is a draft the head cannot make, so a subset costs acceptance about that share.

## Files

`qwen4_draft_cost_probe.py` and `qwen4_verify_rows_split.py` (both in `scripts/bench/`), `probe.json`,
`probe-submit5.json`, `overlap-8.json`, `overlap-4.json`, `rows-split.json`, `rows-split-hc4.json`,
`rows-split-lin4.json`, `rows-split-hc4-lin4.json`, `vocab_cover.py`, `vocab_cover.txt`.
