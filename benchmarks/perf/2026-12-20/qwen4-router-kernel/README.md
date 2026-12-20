# Qwen4's router logits from the bf16 weight (patch 097); verify rows through the MoE kernels not taken

Patch 090 gave Qwen4's router a float32 copy of its bf16 weight, so the float32 matmul stops casting 1 MB
a block on every token. The copy is 2 MB a block, 80 MB a step. Patch 097 computes the same logits from
the bf16 weight as stored, in one kernel with the layout of MLX's one-row matrix-vector kernel for a
256 x 2,048 weight (patch 036's Flint router). It is checked against the matmul on first use; a weight it
does not reproduce keeps the copy. `SGLANG_MLX_QWEN4_ROUTER_KERNEL=1`, on in the `qwen4` preset.

## Exactness

- **Unit test** (`scripts/eval/test_qwen4_moe_kernels_unit.py`, section 4): the kernel's logits equal the
  float32 matmul on sixteen rows.
- **Full model, teacher-forced** (`fidelity.py`, `fidelity.json`): all 512 decode steps give the same
  logits as with the copy, bit for bit, with all 40 blocks on the kernel.
- **Served:** every arm writes the same greedy text as its base, in `decode_ab` and on every omp turn.

## Raw MLX (`router_ab.py`, `router-ab.json`; copy, kernel, kernel, copy, copy, kernel)

| Depth | Copy | Kernel |
|--:|--:|--:|
| 24 | 11.81 / 11.90 / 11.92 ms | 11.53 / 11.55 / 11.64 |
| 8,192 | 12.76 / 12.75 / 12.77 | 12.43 / 12.42 / 12.43 |

## Served (`ab.sh`; display asleep; base, 097, 097, base)

Without the MTP head, `decode_ab.py`, ms a token (`compare-plain.md`):

| Prompt tokens | Base | + 097 | Change |
|--:|--:|--:|--:|
| 479 | 11.90 / 11.95 | 11.61 / 11.61 | −2.6 % |
| 3,799 | 12.76 / 12.80 | 12.50 / 12.48 | −2.3 % |
| 7,583 | 12.85 / 12.84 | 12.55 / 12.63 | −2.0 % |
| 30,391 | 12.97 / 13.04 | 12.71 / 12.81 | −1.9 % |

The six-prompt mix: 83.8 / 84.6 tok/s for the base arms, 85.9 / 86.4 with the kernel.

With the MTP head (the preset as shipped; `compare-head.md`): 8.40 / 8.41 against 8.34 / 8.39 ms at 479
tokens, 9.89 / 9.91 against 9.90 / 9.88 at 3.8K, 9.67 / 9.55 against 9.64 / 9.57 at 7.6K, 10.88 / 10.72
against 10.67 / 10.70 at 30K. The mix reads 91.8 / 92.0 against 92.6 / 92.0, and omp turns 111.9 / 111.4
against 111.4 / 111.5 tok/s with thinking off and 110.5 / 111.1 against 109.6 / 110.2 with it on. All of
it is within the arms' spread: drafting forwards keep patch 030's block.

## Not taken: verify rows through the MoE kernels

`not-taken-097-verify-rows.patch` (with its two unit tests) runs a verify forward's two to four rows
through the same kernels, each row with its own experts, and the router kernel a row at a time. Each
row then equals a one-row step's block bit for bit on qwen36 (54 of 54 rows, against 50 of 54 for patch
030's several-row block). Qwen4's drafting cycles did not move (`cycles.sh`, `cycles.out`; A B B A):

| Depth | Drafts | Preset (a1 / a2) | + MoE verify rows (b1 / b2) |
|--:|--:|--:|--:|
| 1,024 | 1 | 18.55 / 18.15 ms | 18.21 / 18.21 |
| 1,024 | 2 | 24.03 / 24.12 | 24.10 / 24.02 |
| 1,024 | 3 | 30.36 / 30.39 | 30.95 / 30.46 |
| 8,192 | 2 | 26.61 / 26.38 | 26.41 / 26.42 |

MLX's several-row path already runs every row's experts in the same launches. The census in `cycles.out`
(11.43 ms at 24 tokens) is the one-row step with the router kernel.

## Files

`ab.sh`, `ab.out`, `<arm>.json`, `<arm>.out`, `mix-<arm>.json`, `<arm>-<off|on>.json`, `compare-plain.md`,
`compare-head.md`, `router_ab.py`, `router-ab.json`, `fidelity.py`, `fidelity.json`, `cycles.sh`,
`cycles.out`, `cycles-<arm>.json`, `census-097.json`, `not-taken-*`. Logs stay on the rig. Gates ran with
the SGLang v1.0.1 cutover that followed.
