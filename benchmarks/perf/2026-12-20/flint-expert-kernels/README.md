# Flint's routed and shared experts on a decode row in two kernels (change 098, issue #26)

After patch 036's router kernel and mlx-lm's routing, a decode row of Flint's MoE block still ran the three
gathered expert matmuls and their SwiGLU, the shared expert's three matmuls and SwiGLU, and 036's combine.
Change 098 (`moe/flint_expert_kernels.py`) runs them in two kernels, as patches 090 and 096 do for the
Qwen MoE presets:
- `experts_up`: the gate and up rows of the six routed experts and the shared expert, and their SwiGLU;
- `experts_down`: their down rows and 036's combine.

Each dot product follows MLX 0.32's `qmv_fast` for the checkpoint's bits: 4 (flint-int4) or 8 (oQ8e,
8 values a lane in blocks of 256). oQ8e quantizes its shared expert in groups of 128 and its routed
experts in 64; both group sizes are carried. `SGLANG_MLX_FLINT_EXPERT_KERNELS=1`, on in the `flint` preset.

## Exactness

- **Install check:** every block runs both ways on random rows before its call is swapped, and keeps its
  own call if they differ. All 47 MoE blocks pass on flint-int4 and on oQ8e.
- **Unit test** (`scripts/eval/test_flint_expert_kernels_unit.py`, 34 checks): bit-identical at Flint's
  widths for 4-bit, 8-bit and 8-bit with a group-128 shared expert, on patch 036's block and on mlx-lm's.
- **Served:** every arm writes the same greedy text as its base.

## Raw MLX, flint-int4 (`flint_expert_kernels_probe.py`, `probe-int4.json`; off, on, on, off, off, on)

| Depth | Off | On |
|--:|--:|--:|
| 24 | 8.56 / 8.99 / 9.04 ms | 8.37 / 8.56 / 8.73 |
| 8,192 | 10.28 / 10.42 / 10.45 | 10.03 / 9.97 / 10.06 |

The census loader cannot load oQ8e, so its raw step was not timed.

## Served (`ab.sh`, `ab_oq8e.sh`; `decode_ab.py`, greedy, 256 tokens, display asleep; base, 098, 098, base)

oQ8e, the preset's default, ms a token (`compare-oq8e.md`):

| Prompt tokens | Base | + 098 | Change |
|--:|--:|--:|--:|
| 479 | 14.54 / 14.54 | 13.53 / 13.50 | −7.0 % |
| 3,799 | 15.08 / 14.87 | 14.09 / 14.05 | −6.0 % |
| 7,599 | 15.57 / 15.54 | 14.60 / 14.60 | −6.1 % |
| 30,405 | 18.81 / 18.46 | 17.56 / 17.71 | −5.4 % |

flint-int4 (`compare-int4.md`):

| Prompt tokens | Base | + 098 | Change |
|--:|--:|--:|--:|
| 479 | 9.19 / 9.11 | 8.60 / 8.54 | −6.3 % |
| 3,799 | 9.69 / 9.74 | 9.15 / 9.06 | −6.3 % |
| 7,599 | 10.15 / 10.12 | 9.62 / 9.57 | −5.3 % |
| 30,405 | 13.34 / 14.22 | 12.94 / 13.02 | the base arms differ by 6.6 % here |

The first oQ8e run (`declined/`) measured nothing: the kernels then assumed groups of 64 and declined
oQ8e's shared expert.

## At depth, to 128K (`deep/deep.sh`, `deep/driver.txt`; issue #26)

flint-int4 on the published-comparison recipe (one slot, radix cache off, `CTX=131136 MEM_FRAC=0.5`), one
cold request a depth, 256 sampled tokens, four boots: kernels off, on, on, off. Decode tok/s:

| Prompt tokens | Off | On | Change |
|--:|--:|--:|--:|
| 1,035 | 104.7 / 102.5 | 109.2 / 109.9 | +5.8 % |
| 32,811 | 72.7 / 72.7 | 75.9 / 75.9 | +4.3 % |
| 64,993 | 55.5 / 56.3 | 58.3 / 58.3 | +4.3 % |
| 129,873 | 37.0 / 37.3 | 38.4 / 38.1 | +2.9 % |

The kernels take a fixed 0.4 to 0.8 ms off the step, so the share shrinks as the attention read grows:
26.9 to 26.2 ms a token at 128K. Kapitsa's published 45.7 tok/s there is 21.9 ms. Prefill and TTFT are
unchanged (303 to 305 tok/s at 128K), and wired memory stays 29.5 GB.

## Gates and tripwire (`gates-flint.txt`)

The `flint` preset with 098 on, on SGLang v1.0.1: validator 3/3, thinking VERIFIED, codegen, defaults,
sessions and tool edit STRONG, interleaved sessions keep their code words, no kernel failures or
tracebacks. The penalties probe is INCONCLUSIVE on Flint: the model thinks through the probe's budget, so
the unpenalized twin writes nothing to cut (`probe_penalties.py` now reports that instead of FAIL).

The regression tripwire (random-token prompts, 64 tokens) reads 72.3 / 64.0 / 47.2, 71.6 / 60.9 / 46.8 and
72.3 / 62.7 / 43.5 tok/s at 1K / 8K / 32K with the kernels (the last is the armed baseline), 67.5 / 56.1 /
46.3 and 66.7 / 60.5 / 46.0 without. Its earlier baseline was 66.9 / 59.6 / 43.6. The 32K rung moves 8 %
between runs of one arm, so it shows no change either way; `decode_ab` above is the measure at depth.

## Files

`probe-int4.json`, `ab.sh`, `ab_oq8e.sh`, `ab.out`, `ab-oq8e.out`, `<build>-<arm>.json`, `<build>-<arm>.out`,
`compare-<build>.md`, `declined/`, `gates-flint.txt`, `flint-*.json`, `deep/` (`deep.sh`, `driver.txt`,
`boot<n>-kernels<0|1>.json`). Logs stay on the rig.
