# qwen36 on SGLang v1.0.0: the production preset's served checks (stopped at phase C)

`promote.sh` was to clear `qwen36` to go back on the gateway on v1.0.0: phase A on the production
preset (CTX 32768, MAX_RUNNING 8, radix on, port 23340), B decode at depth, C depth recall at 245K,
D the 26-instance SWE-bench cell. Production moved to `qwen4` during phase C, so C and D did not
run; A finished and B has one point. `summary.txt` is the driver's own log. The OOM guard ran
throughout; the A server log has no traceback.

## Phase A against the v0.5.23 receipts

| Check | v1.0.0 | v0.5.23 reference |
|-------|--------|-------------------|
| validate / thinking / vision / video / codegen / defaults | 3/3, VERIFIED, STRONG x4 | same (`../../2026-12-04/v1.0.0-rebase/gates.txt`) |
| sessions (4 conversations) | STRONG, worst follow-up 0.77 s | STRONG, 0.75 s |
| tool edit (`probe_tool_edit.py --n 6`, server default sampling) | STRONG, 6 of 6 | |
| penalties (patch 050) | PASS | |
| thinking under load (solo, 1 and 3 fillers, late fillers) | PASS | |
| interleaved sessions, 3 x 8K x 3 turns | follow-up TTFT 0.20 s mean / 0.28 max against 9.36 s openings, code words right | |
| the same, each round sent at once | follow-ups 0.31 / 0.48 s, code words right (openings 0.21 s: the documents were cached by the run before, same seed) | |
| multi-turn hit determinism, 8K and 24K | hit against hit and hit against cold token-identical at both | the same (`../../2026-11-12/followup/q36-multiturn-hit-determinism.json`) |
| follow-up fidelity, hit against cold, 48 cases (1K and 6K histories, 32 to 3,000 new tokens) | KL mean 0.004 to 0.015 per tail, max 0.087, 31 agreeing steps on average | with patch 033: KL mean 0.0064, max 0.095, 31.7 steps (`../../2026-11-10/micro/VERDICT.md`) |
| batched streams 1 / 2 / 4 / 8, aggregate tok/s | 100.4 / 133.1 / 173.2 / 201.7 | 94.6 / 124.5 / 163.9 / 187.7 (`../../2026-11-29/streams/q36-batched.json`) |
| loops, 40 greedy 2,048-token answers: degenerate / cap / unclosed | 1 / 35 / 22 | 2 / 35 / 24 (`../../../quality/fidelity/README.md`) |
| MMLU 100 / HumanEval 20 / LAB-Bench 175 / needle 1K-16K | 84 % / 85 % / 36.0 % / 3 of 3 | 85 % / 85 % / 32.6 % / 3 of 3 (`../../../quality/Qwen3.6-35B-A3B.json`) |

Two rows are the driver's arguments, not the stack:

- `probe_concurrent_positions.py` ran with its default `--expect exact`, which holds on the serial
  decode path only. The preset batches decode steps (patch 035), and a shared step rounds
  differently from a solo one, so greedy text under company may part at a near-tie; the probe's
  `--expect content` covers that path. Graded that way the run passes: both solo repeats are
  identical to the character and every image request, alone or interleaved, sees the red circle.
- `probe_finish_state_resume.py` needs `--tokenizer`, which the driver did not pass; it did not run.

## Phase B: decode at depth (131,136-token pool, 1024-token chunks, radix off)

| Prompt | Prefill | Decode | Wired peak |
|-------:|--------:|-------:|-----------:|
| 68,471 tokens (v1.0.0) | 473.7 tok/s | 59.25 tok/s | 25.8 GB |
| 64,919 tokens (v0.5.23, `../../2026-11-10/flint/quiet-rearm/q36-deep-preset-a.json`) | 487.7 tok/s | 60.6 tok/s | 28.75 GB |

`published_shape_sweep.py` sizes its prompt from a character estimate; the 140K target came to more
than the 131,136-token pool and was refused (HTTP 400), so there is no 130K point.
