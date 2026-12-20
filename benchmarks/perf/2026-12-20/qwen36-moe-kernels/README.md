# qwen36's MoE block on a decode row in patch 090's two kernels (patch 096)

Qwen3.6-35B-A3B has Qwen4's expert shapes: 256 experts, top 8, 512 wide, a shared expert, hidden 2,048.
Patch 090 runs Qwen4's routed and shared experts on a decode row in two kernels (`experts_up` with the
SwiGLU, `experts_down` with the combine). qwen36 could not take them: its router and shared-expert gate
are 8-bit, and the block is mlx-vlm's `Qwen3_5MoeSparseMoeBlock`. Patches 030 and 032 already run those
two gates as one folded launch and the routing kernel.

Patch 096 keeps that routing and runs 090's kernels after it, with `experts_up`'s shared-gate row
compiled out (`HAS_EG` 0). The rest of the block's launches go: the three gathered expert matmuls and
their SwiGLU, the shared expert's projections and SwiGLU, and the combine.
`SGLANG_MLX_QWEN36_MOE_KERNELS=1`, on in the `qwen36` preset. Verify forwards, batched steps and prefill
keep patch 030's block.

## Exactness

- **Unit test** (`scripts/eval/test_qwen36_moe_kernels_unit.py`, 17 checks): sixteen decode rows at
  three input scales give the 030 + 032 block bit for bit, with random weights at Qwen3.6's widths (64
  experts), 4-bit experts and an 8-bit router and shared gate. Patch 090's own test still passes 14/14.
- **The 40 real blocks** (`qwen36_moe_kernels_probe.py`, `probe.json`): 480 of 480 block calls on
  random decode rows are bit-identical.
- **Full model, teacher-forced** (`fidelity.py`, `fidelity.json`): 1,024 tokens of this repository's README
  prefilled, then 512 decode steps fed one at a time. All 512 give the same logits as the preset without
  the kernels, bit for bit.
- **Served:** every arm writes the same greedy text as its base, in `decode_ab` and on all 25 omp turns.

## Raw MLX (`qwen36_moe_kernels_probe.py`, preset folds and five-part submission, `probe.json`)

Pipelined full-model step, ms; arms off, on, on, off, off, on:

| Depth | Off | On |
|--:|--:|--:|
| 24 | 9.34 / 9.43 / 9.46 | 9.19 / 9.23 / 9.32 |
| 8,192 | 10.27 / 10.31 / 10.32 | 10.11 / 10.13 / 10.17 |

0.15 to 0.17 ms a step, 1.6 to 1.8 %. The decode census charges qwen36's 40 MoE blocks 4.9 ms at 1K
against about 2.7 ms of expert and router bytes (`docs/performance-ceiling.md`). The kernels take out
most of the blocks' launches and save only this much. What is left of the gap is in the expert reads
themselves, which the kernels do as MLX's `qmv_fast` does.

## Served (`ab.sh`; display asleep; base, 096, 096, base)

### Without the MTP head (`DSPARK_DRAFT=`)

`decode_ab.py`, ms a token (`compare-plain.md`):

| Prompt tokens | Base | + 096 | Change |
|--:|--:|--:|--:|
| 479 | 9.94 / 9.90 | 9.56 / 9.59 | −3.5 % |
| 3,799 | 10.37 / 10.27 | 9.98 / 10.04 | −3.0 % |
| 7,583 | 10.82 / 10.61 | 10.35 / 10.43 | −3.0 % |
| 30,391 | 12.90 / 12.73 | 12.53 / 12.54 | −2.2 % |

The six-prompt mix, decode tok/s:

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| pbase1 | 100.5 | 100.3 | 98.1 | 97.6 | 99.1 |
| pk1 | 104.2 | 104.1 | 100.7 | 101.7 | 102.7 |
| pk2 | 104.1 | 104.2 | 101.3 | 101.2 | 102.7 |
| pbase2 | 101.0 | 101.1 | 98.2 | 98.2 | 99.6 |

Served, the kernels save 0.35 to 0.47 ms a token, about twice the raw figure: they also cut the host's
graph work, which the server's step pays.

### The preset as shipped (MTP head, patch 095's policy)

`decode_ab.py`, ms a token (`compare-head.md`):

| Prompt tokens | Base | + 096 |
|--:|--:|--:|
| 479 | 7.92 / 7.93 | 8.08 / 7.96 |
| 3,799 | 7.81 / 7.87 | 7.80 / 7.79 |
| 7,583 | 8.19 / 8.01 | 8.03 / 8.01 |
| 30,391 | 11.73 / 11.37 | 11.28 / 11.37 |

The mix: 119.7 / 118.6 tok/s for the base arms, 117.7 / 118.9 with the kernels. One omp turn per archived
qwen36 session (`qwen36-omp-allenvs-26inst-2026-12-15`, 256 tokens), decode tok/s median:

| Arm | Thinking off | Thinking on |
|---|--:|--:|
| hbase1 | 94.8 | 92.4 |
| hk1 | 93.3 | 92.7 |
| hk2 | 95.0 | 92.7 |
| hbase2 | 93.6 | 93.0 |

With the head, every difference is within the arms' own spread. The kernels do run there: in a separate
run with call counters (not kept), 41,760 of 84,000 MoE block calls over `decode_ab` and the omp turns
took them. The rest were prefill chunks and verify forwards. Drafting forwards, two and three rows, keep
patch 030's block and carry most of a drafted request's time.

## Gates (`gates.sh`, `gates.txt`)

The preset as shipped, with the head and patch 096, passes every served gate. The log shows the kernels
installed on all 40 blocks, no kernel failures and no tracebacks.

| Gate | Result |
|---|---|
| Capabilities | 3/3 |
| Thinking | VERIFIED |
| Codegen, defaults, sessions, vision, video, tool edit | STRONG |
| Penalties | PASS |
| Interleaved sessions | keep their code words |

## Files

`qwen36_moe_kernels_probe.py` (in `scripts/bench/`), `probe.json`, `fidelity.py`, `fidelity.json`, `ab.sh`,
`ab.out`, `<arm>.json`, `<arm>.out`, `mix-<arm>.json`, `<arm>-<off|on>.json`, `compare-plain.md`,
`compare-head.md`, `gates.sh`, `gates.txt`, `tool-edit.json`, `penalties.json`, `interleaved.json`. Logs
stay on the rig.
