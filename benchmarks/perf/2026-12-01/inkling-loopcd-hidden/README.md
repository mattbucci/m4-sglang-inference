# LoopCD modes on inkling2, served: hidden mode keeps the stock answer rate (2026-12-01)

Patch 074's LoopCD-Hidden against stock and patch 053's logit mode on the `inkling2` preset (DSpark draft,
three drafts per verify), one request at a time. Boots in the order stock, hidden, logits, twice (`ab.sh`).
Hidden: `SGLANG_MLX_INKLING_LOOPCD=1 SGLANG_MLX_INKLING_LOOPCD_MODE=hidden` (strength 0.25, thinking excluded).
Logits: `SGLANG_MLX_INKLING_LOOPCD=1` (maximum strength 0.5, lazy reference visits, thinking excluded).

## Answer tokens (the rows LoopCD guides)

Two greedy prompts that think for about 1,000 tokens and then answer for 569 to 662 (`guided_reply.py`; the
stream carries one chunk per token, so answer chunks are timed apart from thinking chunks). Two requests per
prompt per boot, eight per arm.

| | Stock | Hidden 0.25 | Logits 0.5 |
|---|---:|---:|---:|
| Answer tok/s, median (range) | 59.9 (58.9 to 60.5) | 59.8 (59.6 to 60.6) | 51.4 (50.2 to 51.8) |
| Thinking tok/s, prompt 1 / prompt 2 | 54.4 / 49.0 | 56.5 / 49.0 | 53.6 / 48.2 |
| Drafted tokens kept, prompt 1 / prompt 2 | 89 % / 80 % | 92 % / 79 % | 89 % / 80 % |

- Hidden mode answers at the stock rate; logit mode pays 14 % for its six reference visits per guided token.
- Logit mode's replies have the stock replies' token counts on both prompts (these answers are number words
  and textbook sorts, where the final pass is sure and the adaptive strength is near zero), so its draft
  acceptance is the stock one. Hidden mode's fixed strength moved the text: prompt 1 thought for 1,507 tokens
  against 1,011 and answered in 662 against 612.
- Hidden mode's thinking is not the stock model's even though thinking rows are not contrasted: the prompt's
  rows are, and the thinking rows attend to their coda keys.

## Thinking replies at depth

`scripts/bench/dspark_depth_decode.py`, 256 greedy tokens (all thinking), second round of boots:

| Prompt tokens | Stock | Hidden | Logits |
|---|---:|---:|---:|
| 1,096, tok/s | 39.3 | 39.4 | 39.2 |
| 29,520, tok/s | 26.2 | 26.8 | 26.5 |
| 29,520, first token, s | 79.7 | 80.8 | 82.0 |

The first boot of the session read 35.0 tok/s at 1K on stock (the others 39.2 to 39.4); both rounds are in
`summary.json`.

## Gates, hidden mode

Validator 3/3, thinking VERIFIED, codegen 8/8 STRONG (max_tokens 2048), default sampling STRONG.

## Not measured

Quality. A fixed strength moves tokens the adaptive rule leaves alone, so the SWE-bench cell
(`evals/swebench/runs/inkling2-loopcd-hidden-26inst-omp-2026-12-01/`) is the test. Concurrency (batched native
decode is off under either mode while thinking is excluded). Depth past 30K.
