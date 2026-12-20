# A verify forward's rows through Qwen4's decode kernels (patch 094, issue #70)

A drafting forward verifies the newest token and the MTP head's drafts, two to four rows. None of the one-row
kernels of patches 088 to 091 took several rows, so the forward ran mlx-lm's stock path, about 4,000
primitives. Two to four rows were paced by the host (`../qwen4-draft-cost/`).

With `SGLANG_MLX_QWEN4_VERIFY_KERNELS=1`, verify rows take two sets of kernels:
- **GatedDeltaNet kernel.** A second kernel runs patch 089's arithmetic one row at a time, the state in
  registers between rows. Each row's output, and the conv window and state after it, are those of as many
  one-row steps, bit for bit. A wrong draft is cut by running the kernel again over the kept rows, from the
  caches the forward started with (`gdn_cut`, which the draft rollback calls in place of mlx-lm's delta
  rule).
- **Hyper-connection kernels (patch 088).** Up to four rows. They read their projections again for each row,
  which made a verify forward slower while the GatedDeltaNet rows ran mlx-lm's path. Once that forward is
  paced by the GPU, the launches they save outweigh those reads.

## A verify forward of R rows (`qwen4_verify_rows_split.py`, `split-*.json`)

At 1K, ms. Pipelined: each forward built while the previous runs. Spin: pipelined with 4 ms of host work
before each build.

| Rows | Preset: primitives / pipelined / + spin | 094: primitives / pipelined / + spin |
|--:|--:|--:|
| 1 | 1,620 / 11.99 / 12.90 | 1,620 / 12.02 / 12.78 |
| 2 | 4,060 / 17.30 / 20.86 | 2,430 / 16.11 / 17.30 |
| 3 | 4,060 / 20.78 / 23.70 | 2,430 / 19.45 / 19.55 |
| 4 | 4,060 / 24.35 / 26.09 | 2,430 / 23.03 / 22.88 |

The preset's verify forward is paced by the host: 4 ms of spin adds 2 to 3.6 ms. With 094 it is paced by the
GPU from three rows. At 8K: 2 / 3 / 4 rows 19.80 / 23.14 / 26.84 ms (preset) against 18.10 / 21.60 / 25.95.

## Drafting cycles (`qwen4_draft_cost_probe.py`, `cycles-*.json`)

These are the server's cycles, with lazy drafts (patch 093) and the preset's submission in parts. Ms a cycle
at 1K / 8K; the preset is the mean of three runs:

| Arm | One draft | Two | Three |
|---|--:|--:|--:|
| Preset | 19.79 / 22.03 | 25.49 / 27.55 | 31.41 / 33.37 |
| GatedDeltaNet kernel | 19.02 / 21.46 | 24.62 / 27.01 | 30.71 / 32.84 |
| + hyper-connection kernels to 3 rows | 18.60 / 21.12 | 24.10 / 26.65 | 30.67 / 33.04 |
| + hyper-connection kernels to 4 rows (094) | 18.17 / 20.73 | 24.06 / 26.14 | 30.43 / 32.54 |

## What an extra row costs (`qwen4_verify_parts.py`, `parts-*.json`)

Each part runs on R rows, repeated in one graph; GPU ms a call (094):

| Rows | LM head | MoE block | GatedDeltaNet | Hyper-connection read |
|--:|--:|--:|--:|--:|
| 1 | 1.146 | 0.117 | 0.105 | 0.036 |
| 2 | 1.123 | 0.162 | 0.098 | 0.041 |
| 3 | 1.244 | 0.210 | 0.124 | 0.050 |
| 4 | 1.646 | 0.262 | 0.149 | 0.056 |

Per forward, the 40 MoE blocks cost about 2 ms for each row past the first. The LM head costs the same up to
three rows, then 0.5 ms more at four.

### What does not pay (`intermediate/`)

Each of these was built and measured, and none ships:
- **MoE blocks.** The 090 kernels with a grid layer per token gave each row the one-row kernels' output bit
  for bit. At two rows they matched mlx-lm's gather path, and at three and four they were 0.03 and 0.05 ms a
  block slower (`moe-rows.json`, `moe_rows_bench.py`).
- **Reading each expert once.** Adjacent tokens share 3.4 to 3.6 of their eight experts
  (`expert-overlap.json`, `scripts/bench/qwen4_expert_overlap.py`), so a kernel that reads each expert once
  for every token that picked it reads up to 40 % fewer bytes. It was no faster. Rows that repeat one token,
  so share every expert, cost a block the same as random rows, on mlx-lm's path too. A verify row's MoE
  cost is its dot products, not its bytes.
- **Routing one row at a time.** This keeps each row's routing that of a decode row. It cost 0.4 ms a row
  and did not bring verify rows closer to plain decode.

## Fidelity (`qwen4_verify_vs_plain.py`, `fidelity-*.json`)

Plain one-row decode gives the reference logits. The same tokens are then decoded in verify forwards of the
newest token and two drafts. With oracle drafts nothing is cut; with wrong drafts every forward is cut back to
one row. Mean KL from the reference over 96 positions:

| Arm | Oracle | Wrong |
|---|--:|--:|
| Preset | 0.044 | 0.044 |
| 094 | 0.049 | 0.050 |

Verify rows stay as far from one-row decode as they were. Rows through 094's kernels round differently from
mlx-lm's several-row path, so greedy text after a drafting forward can part from 093's. Served on
`decode_ab`'s prompts, plain decode without the head writes the same text as 093 at three depths of four and
as 094 at two (`compare-plain.md`).

## Served (`run.sh`; qwen4 preset with patches 088 to 093 and the MTP head, display asleep; base, rows, rows, base)

The six-prompt mix, decode tok/s:

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| base1 | 80.4 | 95.3 | 79.5 | 97.0 | 88.1 |
| rows1 | 83.7 | 103.4 | 83.3 | 100.0 | 92.6 |
| rows2 | 83.8 | 103.4 | 83.2 | 96.3 | 91.7 |
| base2 | 79.7 | 97.0 | 80.2 | 99.7 | 89.1 |

`decode_ab.py` (repository text, greedy, 256 tokens), ms a token (`compare.md`):

| Prompt tokens | base1 | rows1 | rows2 | base2 | Same text as base |
|--:|--:|--:|--:|--:|---|
| 479 | 8.72 | 8.39 | 8.38 | 8.84 | yes |
| 3,799 | 9.74 | 9.89 | 9.88 | 9.71 | no |
| 7,583 | 10.72 | 9.60 | 9.62 | 10.60 | no |
| 30,391 | 11.07 | 10.68 | 10.70 | 10.86 | yes |

One omp turn per archived session (`replay.sh`, `mtp_head_replay.py`, 256 tokens, greedy):

| Arm | Thinking off: tokens a forward | decode tok/s, median | same text as base1 | Thinking on: tokens a forward | decode tok/s, median | same text as base1 |
|---|--:|--:|--:|--:|--:|--:|
| base1 | 2.80 | 108.0 | 23 of 23 | 2.59 | 104.4 | 26 of 26 |
| rows1 | 2.78 | 112.2 | 21 of 23 | 2.54 | 110.0 | 12 of 26 |
| rows2 | 2.78 | 112.1 | 21 of 23 | 2.54 | 111.2 | 12 of 26 |
| base2 | 2.80 | 108.8 | 23 of 23 | 2.59 | 104.2 | 26 of 26 |

Where the text is the same, the arms compare directly:

| Workload | Gain |
|---|--:|
| `decode_ab` at 479 tokens | +4.7 % |
| `decode_ab` at 30K | +2.6 % |
| omp turns, thinking off | +3.5 % |

Where it parts, the rate compares different tokens:

| Workload | Gain |
|---|--:|
| omp turns, thinking on | +6 % |
| The mix | +4 % |

## The preset with 094 (`gates.sh`, `gates.txt`)

`SGLANG_MLX_QWEN4_VERIFY_KERNELS=1` is on in the `qwen4` preset, and the server logs "MLX Qwen4 verify rows
through the decode kernels: GatedDeltaNet True, hyper-connections True". Every served gate passes on the preset
as shipped, and the log has no tracebacks:

| Gate | Result |
|---|---|
| Capabilities | 3/3 |
| Thinking | VERIFIED |
| Codegen, defaults, sessions, vision, tool edit | STRONG |
| Penalties | PASS |
| Interleaved sessions | keep their code words |

## Files

`run.sh`, `replay.sh`, `probes.sh`, `base*.json`, `rows*.json`, `*.out`, `mix-*.json`, `<arm>-<off|on>.json`,
`compare.md`, `compare-plain.md`, `plain.json`, `split-*.json`, `cycles-*.json`, `parts-*.json`,
`fidelity-*.json`, `expert-overlap.json`, `gates.sh`, `gates.txt`. `intermediate/` holds the variants above
that do not ship. Logs stay on the rig.
