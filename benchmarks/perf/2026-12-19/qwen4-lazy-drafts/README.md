# The MTP head's drafts stay on the GPU (patch 093, issue #70)

`QwenMtpContext.propose_stream` waited on the host for every draft. It evaluated the held positions it fed,
then read each pick back with `.item()` before feeding it to the next head step. The verify forward was built
only after the last read, so the GPU idled while the host built it. In raw MLX a drafting cycle lost 1 to 2.3 ms
to those waits (`../qwen4-draft-cost/`).

With `SGLANG_MLX_LAZY_DRAFTS=1`, `QwenMtpContext.propose_lazy` builds the same drafts as one `[1, n]` int32 array
and hands it to the GPU at once. The runner appends the array to the verify forward's rows and reads it back at
finalize, together with the forward's picks:
- **Stream length limit:** the draft count is cut to it before proposing.
- **Stop tokens:** a draft past a stop token is cut when it is read, and its rows are rolled back as wrong
  drafts.
- **Penalties:** a request with penalty rows proposes on the host, because its verify rows read the drafts.

## Served (`run.sh`; qwen4 preset with patches 088 to 092 and the MTP head, display asleep; base, lazy, lazy, base)

The six-prompt mix, decode tok/s:

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| base1 | 76.1 | 89.8 | 75.5 | 85.8 | 81.8 |
| lazy1 | 79.9 | 95.5 | 81.2 | 89.7 | 86.6 |
| lazy2 | 79.9 | 95.9 | 81.4 | 91.0 | 87.0 |
| base2 | 76.4 | 89.9 | 75.5 | 85.0 | 81.7 |

`decode_ab.py` (repository text, greedy, 256 tokens), ms a token (`compare.md`):

| Prompt tokens | base1 | lazy1 | lazy2 | base2 |
|--:|--:|--:|--:|--:|
| 479 | 9.35 | 8.81 | 8.82 | 9.34 |
| 3,799 | 10.31 | 9.72 | 9.73 | 10.26 |
| 7,583 | 11.26 | 10.78 | 10.81 | 11.23 |
| 30,391 | 11.48 | 11.09 | 10.94 | 11.41 |

One omp turn per archived session (`replay.sh`, `mtp_head_replay.py`, 256 tokens, greedy):

| Arm | Thinking off: tokens a forward | decode tok/s, median | Thinking on: tokens a forward | decode tok/s, median |
|---|--:|--:|--:|--:|
| base1 | 2.80 | 104.5 | 2.59 | 100.0 |
| lazy1 | 2.80 | 109.3 | 2.59 | 104.3 |
| lazy2 | 2.80 | 108.5 | 2.59 | 104.8 |
| base2 | 2.80 | 104.9 | 2.59 | 100.1 |

Every arm writes the same greedy text, and every replayed turn matches the first arm's text. The head proposes
the same drafts and keeps the same share, so tokens a forward do not move.

| Workload | Gain |
|---|--:|
| `decode_ab` | +3.5 to 6 % |
| omp turns | +4 % (thinking off), +4.5 % (thinking on) |
| The six-prompt mix | +6 % |

## The preset with 093 (`gates.sh`, `gates.txt`)

`SGLANG_MLX_LAZY_DRAFTS=1` is on in the `qwen4` preset, and the server logs "MLX lazy drafts enabled". Every
served gate passes on the preset as shipped, and the log has no tracebacks:

| Gate | Result |
|---|---|
| Capabilities | 3/3 |
| Thinking | VERIFIED |
| Codegen, defaults, sessions, vision, tool edit | STRONG |
| Penalties | PASS |
| Interleaved sessions | keep their code words |

## Files

`run.sh`, `replay.sh`, `base*.json`, `lazy*.json`, `*.out`, `mix-*.json`, `<arm>-<off|on>.json`, `compare.md`,
`gates.sh`, `gates.txt`, `run.out`. Logs stay on the rig.
