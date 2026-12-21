# Qwen4's MTP head: gating drafts on the head's own probability (change 102, `SGLANG_MLX_MTP_GATE`)

2026-12-21, M4 Pro 64 GB, SGLang v1.0.1 + 9 patch files, the `qwen4` preset on the 256K recipe
(`CTX=262208 MEM_FRAC=0.5 CHUNKED=1024`) with the shipped short pick (65,536 ids), `run.sh`.

`../qwen4-policy-traces/confidence.txt` found the head's probability of a draft the best predictor of
it being kept (AUC 0.91 against 0.62 for the previous position's hit), and a replay that keeps the
leading drafts with probability >= 0.7 at +13.4 % over no drafts on sampled thinking-on turns (the
shipped policy +7.7 %), if waiting for the head's answer costs 1 ms.

Arms, mirrored: `ship1 gate1 fix3g1 fix3g2 gate2 ship2`.
- ship: the preset as shipped (the adaptive policy).
- gate: `SGLANG_MLX_MTP_GATE=0.7` (the head proposes three, the host reads their probabilities and the
  forward carries the leading ones at >= 0.7).
- fix3g: the gate with the policy off and three drafts proposed every forward
  (`SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=3`).

Replayed omp agent turns, 256 tokens (`scripts/bench/mtp_head_replay.py`), `compare-*.md`, median tok/s
(pooled in brackets):

| arm | greedy, thinking on (26) | greedy, thinking off (13) | sampled, thinking on (52) | sampled, thinking off (26) |
|---|--:|--:|--:|--:|
| ship1 | 111.5 (99.4) | 121.4 (153.8) | 97.1 (88.1) | 109.7 (115.5) |
| gate1 | 102.4 (91.6) | 107.8 (139.4) | 97.3 (84.2) | 101.4 (110.4) |
| fix3g1 | 104.6 (94.0) | 116.8 (145.8) | 101.2 (81.0) | 108.2 (113.1) |
| fix3g2 | 104.0 (93.8) | 118.4 (148.4) | 95.2 (79.2) | 113.0 (105.1) |
| gate2 | 102.8 (91.8) | 108.4 (139.8) | 99.6 (83.7) | 102.5 (97.9) |
| ship2 | 112.4 (99.3) | 120.7 (154.0) | 102.6 (90.5) | 108.2 (104.7) |

Greedy thinking off is the same text in every arm (13 of 13): the gate is 11 % slower (-9 % pooled)
and the gate with three proposals 3 % slower, with more drafts kept (95.4 and 93.6 % against 92.2 %).
With thinking on the gate is 8 % slower. The sampled rows agree or are within their noise.

The gate reads the head's probabilities on the host before the forward is built, which breaks the
overlapped decode loop: the wait is several ms, not the 1 ms the replay charged, and costs more than
the missed drafts it saves.

## What this decides

`SGLANG_MLX_MTP_GATE` stays off (its default). A confidence signal would have to reach the forward
without a host read (chosen on the GPU) to pay.

The display woke at 13:23 (fix3g2 onward, no input; GPU 0 % busy before every arm); the mirrored arms
repeat their first runs within 1.5 % on greedy text.
