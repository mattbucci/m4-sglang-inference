# Qwen4 decode: Rapid-MLX 1.1.9 against the `qwen4` preset on the same weights (issue #67)

Both servers load `mlx-community/Qwen4-35B-A3B-4bit` (snapshot `8f55c017`) and take one request at a time.
`decode_ab.py` sends a seeded word-salad prompt at four depths, three runs a depth: `/v1/completions`,
streaming, temperature 0, `ignore_eos`, 256 tokens. The figure is the median time from the first to the
last streamed token. The display was asleep and GPU busy was 0 % before each arm. Arms ran in this order
(`ab.sh`):

| Arm | Server |
|---|---|
| `rapid` | `rapid-mlx serve <snapshot> --max-num-seqs 1`, defaults (Rapid-MLX 1.1.9, MLX 0.32.5, mlx-lm 0.31.3), telemetry and version check off |
| `rapid-optin` | the same with `RAPID_MLX_QWEN4_FUSED_GDN_DECODE=1 RAPID_MLX_QWEN4_FAST_RMSNORM=1` |
| `sglang-plain` | `scripts/launch.sh qwen4` with `DSPARK_DRAFT=` (no draft), `CTX=40960` (MLX 0.32.4, mlx-lm 0.32.3.dev28) |
| `sglang-mtp` | `scripts/launch.sh qwen4` as served: the MTP head (Dec 7), adaptive 0 to 3 drafts |
| `rapid-again` | `rapid` again, for drift |

## Decode, ms a token / tok/s (`compare.md`)

| Prompt tokens | `rapid` | `rapid-optin` | `sglang-plain` | `sglang-mtp` | `rapid-again` |
|--:|--:|--:|--:|--:|--:|
| 479 | 10.78 / 92.8 | 11.01 / 90.8 | 13.69 / 73.1 | 9.33 / 107.2 | 10.75 / 93.0 |
| 3,799 | 11.34 / 88.2 | 12.18 / 82.1 | 14.96 / 66.8 | 10.23 / 97.8 | 11.38 / 87.9 |
| 7,583 | 11.42 / 87.6 | 12.25 / 81.6 | 15.00 / 66.7 | 14.42 / 69.4 | 11.46 / 87.3 |
| 30,391 | 12.06 / 83.0 | 12.64 / 79.1 | 15.60 / 64.1 | 11.63 / 86.0 | 11.96 / 83.6 |

- **Without a draft, Rapid-MLX decodes 27 to 31 % faster than the preset at every depth.** That is
  3.0 to 3.6 ms a token on the same weights. The two Rapid arms agree within 0.8 %. The engines also
  differ in MLX (0.32.5 against 0.32.4).
- **Its opt-in kernels are slower here**, by 2 to 7 % (see below).
- **With its MTP head the preset leads at three depths of four**: +15 %, +11 % and +4 % at 479, 3,799 and
  30,391 tokens. At 7,583 tokens the head drafts poorly on this text and the preset trails by 21 %.
  Rapid-MLX drafts nothing here: the MLX conversion drops the `mtp.*` tensors, and patch 081 loads them
  from a separate download.
- The greedy texts differ between engines, as two different kernel sets should. They also differ within
  Rapid-MLX across a cache hit and a cold run, at 3,799 and 30,391 tokens.

## What Rapid-MLX runs that the preset does not

Rapid-MLX serves Qwen4 through its own model (`rapid_mlx/models/qwen4_exp.py`), not mlx-lm's. It does not
compile the step. Each fused path is one `mx.fast.metal_kernel` call with its launch plan cached after the
first step. The preset's step is host-bound (patch 086: MLX walking and encoding the graph takes most of
the step), so the count of graph nodes is what to compare. Node counts below are estimates read from the
code, not measured.

| Rapid-MLX path (default on; off with `=0`) | One layer, preset → Rapid | Preset |
|---|---|---|
| Fused GDN decode (`RAPID_MLX_QWEN4_FUSED_GDN_DECODE`): conv, state shift, SiLU, q/k norm, decay and beta, the recurrence and the gated norm in one kernel, the projections as one-row matmuls | about 30 nodes → 3, 30 layers | the input projections folded (086), the rest stock |
| Affine4 MoE (`RAPID_MLX_QWEN35_AFFINE4`): top-k, routed and shared gate/up, SwiGLU in one kernel; routed and shared down, score combine and shared gate in another | about 22 → 3, 40 layers | the router and combine fused (030, 086) |
| Fused hyper-connections (`RAPID_MLX_QWEN4_FUSED_HC`): norm, down and inject matmuls in one kernel, up, SiLU and the mix in another, each branch's write folded into the next layer's norm | about 22 → 4, 40 layers | the arithmetic in three kernels (086); norms and matmuls separate |
| Fused QSA decode (`RAPID_MLX_QWEN4_FUSED_QSA_DECODE`): one projection matmul, one prep kernel (norms, partial RoPE, gate, indexer ring, block keys); past 2,048 keys a score kernel, a gather and SDPA | about 40 (under 2K) or 85 → 15 to 20, 10 layers | q/k/v folded (086) |
| PLE n-gram lookup as two gathers and one dequantize | about 140 → 35, once | stock |

In total, about 3,600 to 4,000 nodes a step for the preset against 1,200 to 1,400. The QSA path fits
the depth curve: from 479 to 3,799 tokens the preset's step grows 1.3 ms and Rapid-MLX's 0.6 ms.

The opt-in arm is slower because `RAPID_MLX_QWEN4_FAST_RMSNORM=1` turns each zero-centred RMSNorm into
about six eager ops. It also makes the fused QSA decode decline, so all ten attention layers fall back to
the stock indexer. `RAPID_MLX_QWEN4_FUSED_GDN_DECODE=1` changes nothing, since that path is already on.

What Rapid-MLX documents about exactness:
- The GDN kernel is byte-checked at install against Rapid-MLX's own reference, which normalises q and k
  differently from mlx-lm.
- Affine4 accumulates experts differently from the composed path. It is admitted at a relative RMS of up
  to 2 %, kept out of MTP verification, and routes on bf16 logits where mlx-lm's Qwen4 routes in float32.
- The hyper-connection and QSA prep kernels have no numerical probe.

The licenses are Apache-2.0, except affine4 (MIT, David Dalcu) and the GDN kernel's MIT-licensed base
(Prince Canuma).

## What each path carries (`ablate.sh`, `ablate/compare.md`)

The same protocol, one Rapid-MLX arm per path switched off with its variable, then all four off, then the
defaults again. The table shows ms a token added against the defaults (10.75 / 11.30 / 11.46 / 11.91 ms; the
repeat arm is within 1.2 %).

| Switched off | 479 | 3,799 | 7,583 | 30,391 | Same greedy text |
|---|--:|--:|--:|--:|---|
| Fused hyper-connections | +2.95 | +3.15 | +3.07 | +2.97 | no |
| Affine4 MoE | +1.30 | +1.53 | +1.45 | +1.34 | no |
| Fused GDN decode | +0.55 | +0.67 | +0.60 | +0.54 | yes, at every depth |
| Fused QSA decode | +0.28 | +0.80 | +0.71 | +0.65 | no (yes at 7,583) |
| All four | +4.33 | +5.11 | +5.01 | +4.89 | no |
| The preset, no draft (`sglang-plain`) | +2.94 | +3.66 | +3.54 | +3.69 | |

- **The paths add up**, to within about a millisecond.
- **Without them Rapid-MLX is 1.2 to 1.5 ms a token slower than the preset**, 15.1 to 16.8 ms. Its lead
  comes from these four kernels, not from the engine around them. Patch 086's folds already beat Rapid-MLX's
  composed path.
- **The hyper-connection kernels carry the most**: 3 ms, 22 % of the step. Patch 086 already takes part of
  the same work (the arithmetic, not the norms and matmuls around it), so porting them gains the preset less
  than 3 ms.
- The fused GDN decode is bit-exact against Rapid-MLX's composed path. The others change greedy text.

## Prefill and the prefix cache

| Prompt tokens | `rapid` TTFT cold / repeat, s | `sglang-plain` TTFT cold / repeat, s |
|--:|--:|--:|
| 479 | 0.70 / 0.02 | 0.63 / 0.07 |
| 3,799 | 5.23 / 2.47 | 4.26 / 0.07 |
| 7,583 | 5.94 / 3.09 | 5.03 / 0.08 |
| 30,391 | 45.68 / 24.26 | 36.53 / 0.11 |

Each depth's prompt extends the one before it, so a cold run starts from a prefix hit on the previous
depth on both servers. On that hit the preset prefills the new tokens about 20 % faster: 22.8K tokens in
36.5 s against 45.7 s. Rapid-MLX serves a repeated prompt from its cache only on the third request: the
second prefills again (4.8, 6.1 and 48.5 s), which is why its repeat median sits between the two.

## Files

`ab.sh` (the driver; it ran after the MTP-head job and brought production back after), `ablate.sh` and
`ablate/` (its arms), `<arm>.json`,
`<arm>.out`, `compare.md`. Server logs stay on the rig (`*.log` is not in git).
