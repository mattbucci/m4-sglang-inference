# Verify rows past Qwen4's sparse-attention budget through the decode kernels: measured, not taken (issue #71)

Past the indexer's 2,048-token budget, each attention layer selects key blocks per query and attends over
them. Patch 091 does that for a decode row in four kernels. A verify forward's two to four rows run
mlx-lm's path:
- **Selection:** every row scores all blocks, the blocks past each row are masked, and each row is sorted,
  some seventy launches a layer.
- **Attention:** mlx-lm's fused several-row sparse kernel, which is built for prefill.

`not-taken-095.patch` (the replay commit `095-mlx-qwen4-verify-qsa`, on top of 094) has each verify row
select and attend as the decode row at its position does, behind `SGLANG_MLX_QWEN4_VERIFY_QSA`:
- **Selection:** 091's two selection kernels, at the row's own length. They pick mlx-lm's positions and mask
  bit for bit.
- **Attention:** 091's in-place two-pass SDPA, which equals a decode row's gather and SDPA bit for bit.

Its unit test passed (33 checks). It does not ship: served, the agentic lane gains less than the noise
floor, and `decode_ab` loses 2 % just past the budget.

## Raw MLX (`probes.sh`, `final.sh`, `variants.sh`; run with the patch applied)

A two-row verify forward, pipelined ms (`variant-*.json`):

| Arm | 3.8K | 8K | 30K |
|---|--:|--:|--:|
| 094 | 18.16 | 18.10 | 19.00 |
| Selection and attention a row at a time | 17.22 | 17.15 | 17.61 |
| Attention a row at a time, mlx-lm's selection | 17.09 | 17.18 | 17.44 |
| Selection a row at a time only (`first-version/`) | | 18.34 | 18.62 |

The gain is the attention: mlx-lm's several-row kernel is slow on a few queries. The selection a row at a time
removes 410 primitives and changes nothing.

Drafting cycles at 8K / 30K, the mean of two runs each (`cycles-*.json`):

| Arm | One draft | Two | Three |
|---|--:|--:|--:|
| 094 | 20.81 / 21.67 | 26.46 / 26.62 | 32.83 / 33.49 |
| The patch | 19.74 / 19.87 | 25.25 / 26.26 | 31.94 / 32.50 |

## Served (`run.sh`; qwen4 preset with patches 088 to 094; base, patch, patch, base)

`decode_ab.py`, ms a token (`compare.md`):

| Prompt tokens | base1 | qsa1 | qsa2 | base2 | Same text as base |
|--:|--:|--:|--:|--:|---|
| 479 | 8.43 | 8.38 | 8.36 | 8.39 | yes |
| 3,799 | 9.89 | 10.10 | 10.12 | 9.87 | yes |
| 7,583 | 9.63 | 13.56 | 13.53 | 9.63 | no |
| 30,391 | 10.72 | 10.26 | 10.33 | 10.65 | yes |

One omp turn per archived session (`replay.sh`):

| Arm | Thinking off: decode tok/s | same text | Thinking on: decode tok/s | tokens a forward | same text |
|---|--:|--:|--:|--:|--:|
| base1 | 116.7 | 23 of 23 | 108.4 | 2.54 | 26 of 26 |
| qsa1 | 117.9 | 18 of 23 | 108.6 | 2.49 | 14 of 26 |
| qsa2 | 118.6 | 18 of 23 | 109.9 | 2.49 | 14 of 26 |
| base2 | 116.1 | 23 of 23 | 108.2 | 2.54 | 26 of 26 |

- **With the same text:**
  - `decode_ab`: +4 % at 30K and −2.2 % at 3.8K. The raw probe gains at 3.8K too, and nothing found here
    explains the served loss.
  - The omp turns: +1.6 % with thinking off and +0.8 % with it on, against a noise floor of about 1 %.
- **Where the text parts:** the patch's rows round as decode rows do, not as mlx-lm's several-row kernel,
  so text after a drafting forward parts more often than with 094.
  - On `decode_ab`'s random-word prompt at 7.6K, the new text is one the head drafts badly: 33 of 69
    drafts kept, against 168 of 170. The policy stops drafting there.
  - With thinking on, the omp turns' text parts on 12 of 26 turns.

## Files

`not-taken-095.patch`, `probes.sh`, `final.sh`, `variants.sh`, `run.sh`, `replay.sh`, `split-*.json`,
`variant-*.json`, `cycles-*.json`, `base*.json`, `qsa*.json`, `*.out`, `<arm>-<off|on>.json`, `compare.md`,
`first-version/`. The probe scripts' `--verify-kernels qsa` and `qsa-attn` existed only with the patch
applied. Logs stay on the rig.
