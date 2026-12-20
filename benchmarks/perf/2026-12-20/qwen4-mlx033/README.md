# MLX 0.33.0 against 0.32.4 on Qwen4's decode: not taken

MLX 0.33.0 brings a faster `affine_qmv` for group-aligned widths, float32 `gemv_wide` for small M (Qwen4's
float32 router), host-side graph savings, and, through 0.32.5, kernels for several-row matvecs and
attention (6 to 16 rows, `sdpa_split`). Rapid-MLX's lead on Qwen4 was measured on 0.32.5. These arms run
the same tree, model and folds, swapping only MLX: the `sglang-100-qwen4` env (0.32.4) against a venv
overlay on it with `mlx==0.33.0` and `mlx-metal==0.33.0`. mlx-lm stays 0.32.3.dev28. Display asleep.

## One-row decode step (`mlx_decode_census.py`, preset folds 030, 086, 088 to 091, 200 MB command buffer)

| Depth | 0.32.4, pipelined | 0.33.0, pipelined |
|--:|--:|--:|
| 24 | 11.70 / 11.71 ms | 11.73 |
| 8,192 | 12.66 | 12.71 |

The family knock-outs agree within their spread (`census-qwen4-mlx0324.json`, `census-qwen4-mlx033.json`).

## Drafting cycles (`qwen4_draft_cost_probe.py --lazy --verify-kernels gdn,hc`, `cycles.sh`, A B B A)

Lazy cycles, ms (one draft keeps two rows, two drafts three, three drafts four):

| Depth | Drafts | 0.32.4 (a1 / a2) | 0.33.0 (b1 / b2) |
|--:|--:|--:|--:|
| 1,024 | 1 | 18.60 / 18.10 | 18.85 / 18.88 |
| 1,024 | 2 | 24.08 / 23.50 | 25.17 / 25.13 |
| 1,024 | 3 | 30.34 / 30.38 | 30.51 / 31.27 |
| 8,192 | 1 | 21.03 / 20.74 | 21.13 / 20.77 |
| 8,192 | 2 | 26.49 / 26.07 | 27.31 / 27.54 |
| 8,192 | 3 | 32.88 / 33.03 | 33.25 / 33.60 |

0.33.0 is no faster on one row and 0 to 7 % slower on drafting cycles, most at two drafts. Its several-row
kernels start at six rows, past what the MTP head verifies. The stack stays on 0.32.4.

## Files

`cycles.sh`, `cycles.out`, `cycles-<arm>.json`, `census-qwen4-mlx0324.json` (with knock-outs, depth 24),
`census-qwen4-mlx0324-nk.json`, `census-qwen4-mlx033.json`.
