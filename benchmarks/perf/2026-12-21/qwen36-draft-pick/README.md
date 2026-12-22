# Qwen3.6's MTP head with the short pick (change 101 on the Qwen3.5-family head)

2026-12-21, M4 Pro 64 GB, the `qwen36` preset as served (MTP head, adaptive drafts, default context),
with `SGLANG_MLX_MTP_PICK_ROWS` per arm, display asleep. Arms in the order base1, p32, p64, p32b, base2.
Each arm: 26 omp agent turns from qwen36's own sessions (`evals/swebench/runs/qwen36-omp-replace-26inst-2026-12-17`,
one a session, thinking off as the lane runs qwen36, 256 tokens, greedy) and the six-prompt mix (two
repeats). `run.sh`, `run.out`, `compare-off.md`.

| arm | pick over | turns: median | pooled | tokens a forward | drafts kept | mix: greedy prose | greedy code | sampled prose | sampled code |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|
| base1, base2 | every row | 95.1, 95.8 | 103.8, 104.4 | 1.39 | 79.6 % | 115.1, 115.1 | 135.0, 135.0 | 107.4, 106.0 | 128.3, 122.4 |
| p32, p32b | ids below 32,768, added tokens, the request's own | 98.7, 99.2 | 106.4, 106.7 | 1.42 | 78.5 % | 115.4, 115.1 | 138.9, 138.6 | 104.1, 104.6 | 126.5, 131.4 |
| p64 | ids below 65,536, added tokens, the request's own | 99.0 | 107.3 | 1.43 | 79.1 % | 120.1 | 142.7 | 106.1 | 132.8 |

Greedy text is the same in 24 to 26 of 26 turns. At 65,536 the turns are +3.7 % in the median and
+3.1 % pooled, greedy code on the mix +5.7 %, greedy prose +4.3 %; 32,768 gains as much on the turns and
less on code. Sampled mix cells move 4 % between the two base arms, so they decide nothing.

qwen36's policy leaves 55 % of forwards on these turns undrafted while 80 % of the drafts it tries are
kept: its cost table (`QWEN36_MOE_STEP_MS`) prices a draft at the full pick. A refit with the short pick
is the next step on #72.

## What this decides

`SGLANG_MLX_MTP_PICK_ROWS=65536` in the `qwen36` preset, as in `qwen4`.

Gates on the preset with that default (`gates.sh`, `gates.out`, `gate-*.out`): validator 3/3, thinking
VERIFIED, vision, video, codegen, default sampling and sessions STRONG, no tracebacks. (The vision and
video lines of `gates.out` were filled in from their `gate-*.out` files: the script's first grep picked a
note line instead of the verdict.)
