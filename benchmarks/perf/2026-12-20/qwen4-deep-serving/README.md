# Where production's decode goes at depth: the MTP head's own context

`../deep-refresh/` read the served `qwen4` preset at 64.5 tok/s at 60K and 50.0 at 120K (one cold sampled
request each), while raw MLX holds a 13.2 ms plain step at 120K (76 tok/s). These runs find the difference.
All served arms use the 256K recipe (`CTX=262208 MEM_FRAC=0.5 CHUNKED=1024`), `decode_ab.py`, 256 tokens.

## Served, with and without the head (`bisect.sh`, `bisect_sampled.sh`; three runs a depth)

Decode tok/s (ms a token):

| Prompt tokens | No head, greedy | Head, greedy | No head, sampled | Head, sampled |
|--:|--:|--:|--:|--:|
| 30,391 | 79.1 (12.64) | 81.5 (12.28) | 77.4 (12.92) | 76.8 (13.03) |
| 60,792 | 77.9 (12.84) | 86.4 (11.58) | 76.2 (13.12) | 69.5 (14.39) |
| 121,606 | 74.9 (13.35) | 69.0 (14.50) | 73.6 (13.59) | 62.5 (16.00) |

Without the head the served step matches raw MLX at every depth. With it, sampled requests (the agent
lane's mode) lose 9 % at 61K and 15 % at 122K, and greedy loses 8 % at 122K.

## Served cost of a forward by draft count (`fit.sh`, `fit.py`, `fit.txt`; two runs a depth, greedy)

ms a forward with no draft and one, two and three fixed drafts:

| Prompt tokens | No draft | One | Two | Three |
|--:|--:|--:|--:|--:|
| 479 | 11.60 | 19.11 | 25.06 | 31.04 |
| 3,799 | 12.42 | 22.06 | 28.09 | 34.98 |
| 7,583 | 12.48 | 21.90 | 28.17 | 35.24 |
| 30,391 | 12.74 | 23.37 | 30.43 | 38.61 |
| 60,792 | 12.88 | 24.20 | 32.59 | 41.25 |
| 121,606 | 13.36 | 26.88 | 37.88 | 49.02 |

The draft policy's table (`dspark_policy.QWEN4_STEP_MS`) has rows at 1K and 8K and holds the 8K row flat
beyond it; its 8K row was built from the 1K increments. It prices one draft at 1.52 times a plain step at
every depth past 8K. Measured, that ratio is 1.75 at 7.6K and 2.01 at 122K, so the policy drafts where a
draft loses. `fit.txt` ends with the table these arms give.

## What makes drafting forwards dear at depth

Raw MLX (`../deep-refresh/qwen4-cycles.json`) read 23.6 / 29.2 / 35.3 ms for one to three drafts at 120K,
well under the served 26.9 / 37.9 / 49.0. Ruled out, then found:

- **Rejected drafts** (`reject-probe.json`, `qwen4_draft_cost_probe.py --reject`): a cycle that rolls
  every draft back costs the same as one that keeps them (29.15 against 29.16 ms for two drafts at 120K).
- **The server's phases** (an event trace on a two-draft server, not kept): a forward costs the same
  whether or not it rejected (36.1 to 36.7 ms at 122K); the whole rise with depth sits before the launch.
- **The head's own context** (`cycles-head-history.json`, `--head-history`): the probe gave the head 16
  positions, where the server feeds it the whole prompt (`QwenMtpContext.keeps_prompt`). With the head
  holding the prompt, raw cycles at 120K read 28.8 / 39.3 / 46.8 ms, the served figures.

The head is one Qwen4 decoder layer with its own attention and indexer caches. Alone
(`head-depth.json`, `qwen4_mtp_head_depth_probe.py`):

| Head context | One draft step | Feed of 2 / 3 / 4 verified rows |
|--:|--:|--:|
| 1,024 | 0.82 ms | 0.94 / 1.12 / 1.23 ms |
| 32,768 | 1.23 | 1.54 / 1.77 / 2.17 |
| 122,880 | 1.97 | 2.72 / 3.21 / 4.53 |

A step at 122K is 1.55 ms of attention (0.49 of it the indexer) and copies no cache buffer (peak memory
rises 27 MB a step; `head_parts.py`). The sparse-attention decode kernels on the head's layer change
nothing (`head-depth-qsa.json`). Next to a verify forward the head's deep context costs 5 to 11 ms a
drafting forward at 120K.

## Files

`bisect.sh`, `bisect.out`, `bisect_sampled.sh`, `bisect-sampled.out`, `plain*.json`, `head*.json`, `fit.sh`,
`fit.py`, `fit.out`, `fit.txt`, `fit-*.json`, `reject-probe.json`, `cycles-head-history.json`,
`head-depth.json`, `head-depth-qsa.json`, `head_parts.py`. Logs stay on the rig.
