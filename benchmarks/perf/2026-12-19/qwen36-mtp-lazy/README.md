# qwen36's MTP head with lazy drafts: fixed draft counts

The Qwen3.6-35B-A3B checkpoint ships an MTP head (`~/AI/models/mtp-drafts/Qwen3.6-35B-A3B-mtp`, extracted by
`scripts/extract_qwen_mtp.sh`). It drafts through `QwenMtpContext`, so patch 093's lazy drafts apply to it.
Without them the head lost on prose and stayed opt-in. These arms are the qwen36 preset with the head at a
fixed draft count, display asleep.

## The six-prompt mix (`fit.sh`, `fit.txt`)

| Arm | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean | ms a forward |
|---|--:|--:|--:|--:|--:|--:|
| No head | 101.2 | 101.3 | 98.5 | 98.8 | 99.9 | 9.88 to 10.16 |
| One draft, lazy | 111.5 | 120.4 | 104.2 | 113.7 | 112.4 | 16.12 to 16.57 |
| Two drafts, lazy | 107.4 | 133.4 | 101.6 | 119.1 | 115.4 | 20.82 to 21.98 |
| One draft, eager | 106.3 | 115.9 | 97.6 | 108.1 | 107.0 | |

The head keeps 73 to 80 % of single drafts on prose and 89 to 95 % on code. Lazy drafts are worth 5 points of
one draft's gain.

## At depth and on omp turns (`ab.sh`; arms plain, one draft, two drafts, plain)

`decode_ab.py` (repository text, greedy, 256 tokens), ms a token (`compare.md`):

| Prompt tokens | plain1 | One draft | Two drafts | plain2 |
|--:|--:|--:|--:|--:|
| 479 | 9.87 | 8.55 | 7.48 | 9.87 |
| 3,799 | 10.27 | 8.99 | 7.86 | 10.27 |
| 7,583 | 10.64 | 9.13 | 7.98 | 10.62 |
| 30,391 | 12.86 | 12.31 | 13.23 | 12.66 |

Ms a forward, proposals included, from the server's lookup lines on these requests:

| Prompt tokens | No draft | One draft | Two drafts |
|--:|--:|--:|--:|
| 479 | 9.87 | 16.14 | 21.23 |
| 3,799 | 10.27 | 16.93 | 22.10 |
| 7,583 | 10.63 | 17.42 | 22.69 |
| 30,391 | 12.76 | 22.16 | 31.14 |

Past 8K a drafting forward grows faster than the plain step. At 30K two drafts lose (68 % kept), while one
still gains.

One omp turn per archived qwen36 session (`qwen36-omp-allenvs-26inst-2026-12-15`, 256 tokens, greedy), decode
tok/s median:

| Arm | Thinking off | tokens a forward | Thinking on | tokens a forward |
|---|--:|--:|--:|--:|
| plain1 | 90.6 | 1.00 | 89.8 | 1.00 |
| One draft | 95.8 | 1.75 | 94.2 | 1.79 |
| Two drafts | 97.2 | 2.24 | 93.6 | 2.28 |
| plain2 | 90.6 | 1.00 | 89.8 | 1.00 |

Drafting changes greedy text: the verify rows round as mlx-vlm's several-row forward does. 13 of 25 turns keep
plain decode's text with thinking off, and 5 of 25 with it on.

Neither count wins everywhere:
- **Two drafts:** the best short and on code.
- **One draft:** the better choice at 30K.

`../qwen36-mtp-adaptive/` measures the adaptive policy built on these costs (patch 095).

## Files

`fit.sh`, `fit.txt`, `ab.sh`, `<arm>.json`, `<arm>.out`, `<arm>-<off|on>.json`, `compare.md`. Logs stay on
the rig.
