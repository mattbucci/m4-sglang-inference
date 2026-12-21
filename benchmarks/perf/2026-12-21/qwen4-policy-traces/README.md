# Qwen4 draft policies on recorded agent turns: profiles, a refit, and what predicts a kept draft

2026-12-21, M4 Pro 64 GB, the `qwen4` preset with change 101's short pick (32,768 ids), 256K recipe.

## Profiles (`profile.sh`, change 102's `SGLANG_MLX_LOOKUP_PROFILE`)

Three fixed drafts at every position of a request; the forward keeps none, so each position records how
many of its drafts would have been kept, the head's probability of each draft (`conf`) and the target's
largest probability on the row (`top`). Replayed omp turns (`../qwen4-draft-policy/` turn sets, 256
tokens): 78 sampled requests with thinking on, 39 with thinking off, 26 and 13 greedy; 18,950 positions.
`profile-ab.jsonl` holds decode_ab's six depths (first run, without `conf`).

## Refit (`fit.sh`, `fit.txt`, `fit-table.json`)

ms a forward by verify rows with the short pick; see `../qwen4-draft-pick/README.md` section 4.

## History-only policies (`sim-history.txt`, `scripts/bench/draft_policy_sim.py --trace`)

Policies replayed exactly on the recorded requests, with the refitted costs, against no drafts:

| | sampled, on | sampled, off | greedy, on | greedy, off |
|---|--:|--:|--:|--:|
| shipped (table and prior as shipped) | +7.7 % | +23.9 % | +20.8 % | +33.9 % |
| refitted table, flat prior 0.85, optimism/backoff/burst | +9.8 % | +30.1 % | +25.2 % | +40.1 % |
| best fixed count, chosen a request | +12.9 % | +32.9 % | +26.4 % | +41.5 % |
| drafts exactly what is kept | +34.5 % | +47.0 % | +43.8 % | +49.9 % |

The first draft is kept at 78 % of sampled thinking-on positions, and the second and third as often
once the one before is (79 %, 81 %); the shipped prior has 62 % and 34 %. Misses are short (a median run
of one), so a request's recent hits say little about the next position (AUC 0.62).

## What predicts a kept draft (`confidence.py`, `confidence.txt`)

Area under the ROC curve for the first draft being kept, sampled thinking on:

| signal | AUC |
|---|--:|
| the head's probability of its draft (`conf`) | 0.907 |
| the target's largest probability one position back | 0.743 |
| whether the position before kept its first draft | 0.616 |

The head's probability is as good for the second and third drafts (0.906, 0.909), and on the other three
turn sets (0.94, 0.92, 0.92). Drafts under 0.3 are kept 21 % of the time, over 0.95 94 %.

Gating on it (the forward carries the leading drafts at or above a threshold; the head always runs its
three picks, and the verify forward waits for their probabilities):

| wait | sampled, on | sampled, off | greedy, on | greedy, off |
|---|--:|--:|--:|--:|
| 1 ms, gate 0.7 (0.5 to 0.7 best) | +13.4 % | +31.1 % | +24.7 % | +37.3 % |
| 2 ms | +9.0 % | +26.7 % | +20.7 % | +33.3 % |
| 3 ms | +4.8 % | +22.7 % | +16.9 % | +29.5 % |

It pays where the wait is about a millisecond: the lazy drafts of change 093 removed one to two
milliseconds of host waits a cycle, and this brings one back. `../qwen4-draft-gate/` measures it served.
