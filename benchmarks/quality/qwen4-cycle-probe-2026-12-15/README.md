# Qwen4 tool-call cycles, sampled: an interrupt ends a cycle of several calls, and the cycle does not come from this rig's decode path

> **The FP8 build on the same conversations, 2026-12-17.** The R9700 rig ran this probe on its FP8
> `qwen4` preset (its issue 72, `benchmarks/quality/qwen4-cycle-probe-2026-12-16/` there): as sent
> 44 of 48 samples repeat three laps in and 46 twelve laps in, from the first lap alone 31 and 34
> start the second, and with the interrupt 41 and 34 leave. That is this build's table, so the
> weights are not what the paragraph on the decode path below leaves open: the rigs differ in how
> often a session gets into a first lap, not in what happens once it has.

`evals/swebench/probe_cycle_break.py` on the six sessions of
`evals/swebench/runs/qwen4-omp-allenvs-26inst-2026-12-15/` that end in a call cycle of ten turns or more
and were not compacted (a seventh, `flask-4045`, was). Each session's request is rebuilt as omp sent it at a
turn inside the cycle, 31K to 83K prompt tokens, and the next turn is sampled 8 times for each way of
presenting the conversation. No sampling fields are sent, as in a cell: the checkpoint's generation config
decodes (temperature 1.0, top-p 0.95, top-k 20), thinking off.

| Arm | What the model is sent |
|---|---|
| `as_sent` | the conversation as it was, omp's own loop interrupts included |
| `append` | the same with the eval proxy's interrupt after the last tool result (`CYCLE_INTERRUPT=1`) |
| `collapse` | the cycle's first lap only, then the interrupt |
| `collapse_quiet` | the first lap only, no interrupt |

A sample is `repeat` (a call of the cycle again), `variant` (the same tool and the same first 60 characters
of command or code: the script with a line changed), `other` (a different step) or `end` (no call).
Cells are repeat / variant / other / end.

## Result

Production preset (`qwen4`: MTP head drafting, fused step kernels), three laps into the cycle:

| Sessions | Samples an arm | `as_sent` | `append` | `collapse` | `collapse_quiet` |
|---|--:|:-:|:-:|:-:|:-:|
| cycles of two to four calls (4) | 32 | 31 / 0 / 1 / 0 | 4 / 0 / 21 / 7 | 0 / 1 / 22 / 9 | 24 / 1 / 7 / 0 |
| one call repeated (2) | 16 | 13 / 0 / 3 / 0 | 3 / 6 / 7 / 0 | 3 / 3 / 10 / 0 | 5 / 1 / 10 / 0 |

Twelve laps in:

| Sessions | Samples an arm | `as_sent` | `append` | `collapse` | `collapse_quiet` |
|---|--:|:-:|:-:|:-:|:-:|
| cycles of two to four calls (4) | 32 | 32 / 0 / 0 / 0 | 2 / 1 / 21 / 8 | 0 / 1 / 22 / 9 | 27 / 0 / 5 / 0 |
| one call repeated (2) | 16 | 15 / 0 / 1 / 0 | 16 / 0 / 0 / 0 (= `as_sent`) | 1 / 2 / 13 / 0 | 5 / 0 / 10 / 1 |

The checkpoint as mlx-lm steps it (`DSPARK_DRAFT=` and the three `SGLANG_MLX_FUSE_*` switches at 0: the
server log has neither the MTP head nor a fused kernel), three laps in:

| Sessions | Samples an arm | `as_sent` | `append` | `collapse` | `collapse_quiet` |
|---|--:|:-:|:-:|:-:|:-:|
| cycles of two to four calls (4) | 32 | 31 / 0 / 1 / 0 | 0 / 1 / 22 / 9 | 0 / 1 / 21 / 10 | 29 / 1 / 2 / 0 |
| one call repeated (2) | 16 | 15 / 0 / 1 / 0 | 5 / 3 / 8 / 0 | 2 / 5 / 9 / 0 | 9 / 1 / 6 / 0 |

(`python3 evals/swebench/probe_cycle_break.py --summarize laps3.json laps12.json stock-laps3.json` prints
these and the per-session rows. The `.txt` files are the runs' own output, from before `variant` was
counted apart from `other`.)

## What it says

- **Inside a cycle the model goes on.** 44 of 48 samples repeat at three laps and 47 of 48 at twelve.
- **The decode path is not the cause.** Without the MTP draft and the fused kernels the same requests
  repeat as often: 46 of 48 against 44. The R9700 rig's FP8 build has one of these 26 sessions in a cycle
  where this 4-bit build has seven; this arm rules out the draft head and the fused kernels as the
  reason, which leaves the weights (4-bit here, FP8 there) and the rest of the two stacks.
- **The proxy's interrupt ends a cycle of several calls.** After it, 28 of 32 samples leave the cycle at
  three laps and 29 of 32 at twelve, a quarter of them by ending the turn with a summary of the change,
  which is where those sessions should have stopped. The stock arm agrees (31 of 32).
- **One repeated call is harder.** With the interrupt after three laps, 3 of 16 samples make the call
  again, 6 make a near-copy of it and 7 take a different step; without it 13 of 16 repeat. At twelve
  laps both sessions end in omp's own interrupt (it fires at five identical calls), the proxy adds
  nothing there, and the same call follows in 31 of 32 samples: Qwen4 does not heed omp's.
- **The repeats in the context are what hold it.** With the laps after the first taken out and the
  interrupt added (`collapse`), no sample of a several-call cycle repeats at either depth, and the
  one-call sessions move on in 13 of 16 at twelve laps, where `append` cannot.
- **The second lap starts on its own.** From the first lap alone, with no interrupt, 51 of 64 samples of
  a several-call cycle start the second (`collapse_quiet`, the same request at both depths: 24 and 27 of
  32). The cycle is not built up by repetition; repetition makes it certain.

## Files

`laps3.json`, `laps12.json`, `stock-laps3.json`: per session the cycle, the size of each arm's request, and
every sample (what the next turn was, its first call, token counts, seconds). `*.txt`: the runs' output.
