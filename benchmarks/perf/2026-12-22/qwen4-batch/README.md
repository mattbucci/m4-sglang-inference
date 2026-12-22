# qwen4 on four slots: requests decoding together share one forward

2026-12-22, M4 Pro 64 GB, SGLang v1.0.1 + 9 patch files, the `qwen4` preset (32K). The display was awake and
the desktop in use throughout (GPU 10 to 12 % busy before each arm), so the rates read a little low.

No code changed. mlx-lm's Qwen4 already reads each row's own positions and index block keys from a merged
cache, and the runner's batched native decode (patches 056 and 058, written for Inkling) merges, extends and
extracts its cache lists as they are. The preset now sets `MAX_RUNNING=4` and `SGLANG_MLX_INKLING_BATCH=1`
at a context up to 65,600 tokens; a longer context (the 256K recipe) and the loop adapter keep one slot.

## Throughput (`run.sh`, `run.out`; `final.out` for the preset as shipped)

Greedy streams of 200 tokens on 216-token prompts, total tok/s (per stream in brackets):

| streams | one forward a request, four slots | batched | the preset as shipped |
|--:|--:|--:|--:|
| 1 | 90.7 | 90.2 | 91.4 |
| 2 | 86.9 (43.4) | 109.2 (54.6) | 110.0 (55.0) |
| 4 | 88.9 (22.2) | 148.8 (37.2) | 150.0 (37.5) |

A request alone decodes on the one-row kernels and drafts as before: the six-prompt mix reads 82.9 / 104.7
greedy prose / code and 81.0 / 97.7 sampled on the four-slot server (`gates.out`). Rows of a shared step do
not draft. Prefill is one request at a time.

## Each request gets its own answer

- `scripts/eval/test_qwen4_batch_unit.py` (tiny random Qwen4, float32): three rows of 5 / 23 / 41 tokens on an
  indexer budget of 8 give the logits of each decoded alone (2e-6), across a leave, a join, an extracted row,
  and through the runner's chained and regrouped steps. 12 checks.
- `copy_check.py` (`copy.out`, `copy-found.txt`): four requests each open with a different paragraph, sit at
  184 / 1,318 / 2,996 / 7,586 prompt tokens, and are asked for their paragraph back. Alone and together (three
  times) the 184, 1,318 and 7,586-token rows return their own paragraph whole; the 2,996-token one declines the
  task alone and together (it comments on the filler text), so it shows nothing either way.
- The gates run all at once, so their requests share steps (`gates.out`, `final.out`): validator 3/3,
  thinking VERIFIED, vision, codegen and default sampling STRONG, twice; and one at a time, the same.
- `check.py` compares greedy text on filler prompts, which part at the first near-tie on any change of
  rounding (1 to 3 shared tokens): it shows nothing and is kept for the record. Its follow-up turn beside
  three streams took 3,272 of 3,355 prompt tokens from the prefix cache (server log; the response's
  `cached_tokens` is not filled in native cache mode).

## Memory (`depth.py`, `final.out`)

Four 28K-token requests at once: all complete in 181 s (prefill is serial), wired memory peaks at 45.9 GB
and returns to 36.8 GB. No tracebacks in any run.
