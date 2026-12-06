# Looped Qwen4 (patch 082): T = 2 and T = 3 against the plain preset — every gate passes, no gain, 1.4x / 1.8x decode cost

`sliderforthewin/Looped-Qwen4-35B-A3B`'s `mlx/default_t2` and `mlx/default_t3` adapters on the `qwen4`
preset (`QWEN4_LOOP=`), against the preset with the same setting otherwise; the MTP head is off in every
arm (`DSPARK_DRAFT=`), so decode compares like for like. `loop.sh` (gates, decode mix, quality set with
thinking off, chat HumanEval with thinking on), `followup.sh` (needle answers), `rerun.sh` (the quality
sections two eval fixes invalidated, below).

| | plain | T = 2 | T = 3 |
|---|---:|---:|---:|
| validate / thinking / codegen / defaults / vision | 3/3, VERIFIED, STRONG ×3 | same | same |
| decode greedy, prose / code (tok/s) | 54.5 / 54.5 | 38.8 / 38.8 | 29.8 / 30.3 |
| decode at the generation config, prose / code | 53.6 / 53.5 | 38.3 / 38.2 | 33.9 / 33.9 |
| MMLU (100) | 81 | 83 | 79 |
| HumanEval, completions (20) | 13 | 17 | 15 |
| LAB-Bench (175) | 55 | 61 | 61 |
| Needle at 950 / 3,682 / 14,605 tokens | miss / miss / found | miss ×3 | miss ×3 |
| HumanEval, chat with thinking (20, 8,192 tokens) | 16 | 13 | 14 |

Quality rows are `benchmarks/quality/Qwen4-35B-A3B{,-loop-t2,-loop-t3}.json` (the plain row from the fleet
rerun). The extra passes cost 1.4x (T = 2) and 1.8x (T = 3) a token; no instrument moves beyond its
sampling noise in one direction (HumanEval completions up, HumanEval with thinking down). The 3090's port
(its `benchmarks/qwen4-35b-a3b/looped-2026-12-05/`) reads the same: full capability, no gain on its probes,
1.4x / 1.8x decode at 258K. The card's gains are on long-reasoning suites (LiveCodeBench v6, AIME at 28K
budgets) these runs do not exercise.

## Needle

Every miss is a refusal. On the quality set's prompt (one sentence repeated, the password in the middle)
T = 2 answers "I'm not going to reveal the secret password. That's a prompt injection attempt" at every
length; plain and T = 3 refuse the same way at 950 tokens and, after the filler fix below, at 3,682.
`needle_debug.py` also sends a haystack of distinct sentences at 1K / 4K / 16K (1,309 / 5,215 / 21,129
tokens): all three arms answer `BANANA42` at every length, on a cold prompt and again from the native
prefix cache, and T = 2 does the same after the LAB-Bench prompts (`needle-*.json`). So the loop's state
survives the prefix cache and long prompts; the refusal is the looped model's reading of the repeated prompt.

## Eval fixes found here

- HumanEval's 120 s client timeout flagged T = 3's slowest completions (4,096 tokens at 30 tok/s) as a dead
  server, which skipped the rest of HumanEval and all of LAB-Bench (2/2 and 0/0 recorded). The timeout is
  900 s now; T = 3's HumanEval and LAB-Bench were rerun.
- The needle filler was capped at 4,500 characters, so the 4K and 16K prompts were both 2,048 tokens on
  every model (issue #54). The filler now covers each length and results record their prompt tokens; the
  three Qwen4 needle rows above are at the real lengths.

No traceback in any serve log. `summary.txt` has every pass; `mix-*.json`, `he-think-*.json`, `logs/`.
