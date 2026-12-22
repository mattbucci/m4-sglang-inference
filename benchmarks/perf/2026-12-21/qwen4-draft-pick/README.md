# Qwen4's MTP head: the draft pick over a short list of LM-head rows (change 101)

2026-12-21, M4 Pro 64 GB, SGLang v1.0.1 + 9 patch files, MLX 0.32.4, the `qwen4` preset on the 256K
recipe (`CTX=262208 MEM_FRAC=0.5 CHUNKED=1024`), display asleep for every arm.

A draft is the argmax of the target's LM head (248,320 rows, 4-bit) on the head's output row, one
matmul over the whole vocabulary for every draft. A draft is checked by the target, so it only has to
be right often: the pick can read the rows of likely tokens and nothing else.

## 1. What the pick costs (`pick-probe.json`, `scripts/bench/qwen4_draft_pick_probe.py`)

Raw MLX, one row, median of 200:

| pick over | ms |
|---|--:|
| every row (248,320) | 1.41 |
| 65,536 rows | 0.52 |
| 32,768 rows | 0.35 |
| 16,384 rows | 0.27 |
| 8,192 rows | 0.24 |

The final mixer before the LM head is 0.19 ms of each; one step of the head's layer at 4,096 rows of
history is 0.96 ms. The logits of the listed rows are the full layer's, bit for bit.

## 2. Which rows (`coverage.py`, `coverage.txt`)

The 509,499 tokens Qwen4 generated in 49 archived omp sessions (text, thinking and tool calls), by token
id. Qwen's ids run close to frequency order (half of the generated tokens are below id 1,302):

| token ids below | of generated tokens | with the ids the request already used |
|--:|--:|--:|
| 8,000 | 77.6 % | 98.3 % |
| 16,000 | 85.0 % | 98.9 % |
| 32,000 | 92.9 % | 99.4 % |
| 64,000 | 98.5 % | 99.8 % |
| 100,000 | 99.9 % | 100.0 % |

So the list is three parts and needs no corpus: the first `SGLANG_MLX_MTP_PICK_ROWS` rows, the last
1,024 (the added tokens: the chat and tool-call markers), and the rows of every token id the request
has used (prompt and output), gathered as they come. A request whose decoded tokens keep falling
outside its rows (over 5 %) picks over every row.

## 3. Served (`run.sh`, `run2.sh`, `compare-*.md`)

Replayed omp agent turns, 256 tokens: one a session with thinking on (26 turns, 16K-token prompts) and
13 with thinking off. Greedy text is the same in every arm, so those rows compare turn by turn; the
sampled rows are the way omp sends the turns (no sampling fields, temperature 1.0; three requests a
turn; thinking on compared pooled, thinking off by the median).

| arm | pick over | greedy, thinking on: median | pooled | drafts kept | greedy, thinking off: median | pooled | drafts kept |
|---|---|--:|--:|--:|--:|--:|--:|
| base | every row | 107.2 | 94.7 | 85.3 % | 113.2 | 145.3 | 92.2 % |
| pick1 | ids below 65,536, added tokens | 107.5 | 98.4 | 83.9 % | 120.8 | 148.9 | 89.4 % |
| x64 | ids below 65,536, added tokens, the request's own | 112.6 | 99.3 | 85.4 % | 121.6 | 154.4 | 92.2 % |
| x32 | ids below 32,768, added tokens, the request's own | 114.6 | 100.6 | 85.2 % | 124.1 | 156.4 | 92.2 % |

tok/s; 26 and 13 turns, the same text in every arm. The base arm repeats the two shipped arms of
`../qwen4-draft-policy/` (105.1 and 105.3 median, 95.1 and 95.0 pooled, 85.3 % kept).

Without the request's own rows 1.4 to 2.8 points fewer drafts are kept, and a missed draft takes the
drafts after it; with them the kept share is the full pick's and the whole of the cheaper pick shows:
+6.9 % median and +6.2 % pooled with thinking on, +9.6 % and +7.6 % with thinking off, at 32,768 ids.
32,768 beats 65,536 by 1 to 2 % at the same kept share.

The way omp sends the turns (base and pick1 only; pick1 is the list without the request's own rows):

| arm | thinking on (78 requests): median | pooled | drafts kept | thinking off (39): median | drafts kept |
|---|--:|--:|--:|--:|--:|
| base | 97.7 | 84.0 | 74.2 % | 103.5 | 84.5 % |
| pick1 | 98.8 | 88.8 | 74.3 % | 110.0 | 83.4 % |

`run.sh`'s third arm (pick1 again) was replaced by `run2.sh`'s two arms once the first greedy replay
showed the kept share falling.

## 4. What a drafting forward costs now (`../qwen4-policy-traces/fit.sh`, `fit.txt`)

Fixed draft counts, `decode_ab` greedy, the 32,768 pick; ms a forward with its proposals, before
(`../qwen4-draft-policy/fit.txt`) and after:

| prompt tokens | one draft | two drafts | three drafts |
|--:|--:|--:|--:|
| 479 | 19.2 → 18.6 | 25.1 → 22.9 | 31.6 → 29.0 |
| 3,799 | 22.1 → 21.5 | 28.1 → 25.7 | 34.9 → 31.8 |
| 7,583 | 21.9 → 21.3 | 28.0 → 25.8 | 35.1 → 32.0 |
| 30,391 | 22.8 → 22.4 | 29.4 → 27.4 | 36.2 → 33.1 |
| 60,792 | 23.3 → 22.7 | 29.9 → 27.9 | 36.6 → 33.6 |
| 121,606 | 24.3 → 24.3 | 31.2 → 31.1 | 37.7 → 37.6 |

The same drafts are kept at every depth (99 / 81 / 99 / 95 / 96 / 84 % with one draft). Up to 61K a
forward with two or three drafts is 2.0 to 3.1 ms shorter. At 122K it is not: the pick is the short one
there too (the prompt holds six token ids past 32,768), so the forward at that depth is not waiting on
the head.

## 5. Short prompts (`mix.sh`, `mix.out`)

The six-prompt mix (200 tokens; three prose and three code prompts of a sentence each; greedy and with
no sampling fields), default preset, arms by the list's first range in mirrored order, tok/s:

| arm | greedy prose | greedy code | defaults prose | defaults code | drafts kept |
|---|--:|--:|--:|--:|--:|
| every row | 84.5, 84.2 | 103.0, 103.2 | 83.0, 82.7 | 97.4, 97.8 | 74.8, 75.0 % |
| 32,768 | 84.0, 84.1 | 99.9, 99.9 | 82.9, 84.0 | 98.5, 99.0 | 74.8, 75.5 % |
| 65,536 | 85.7, 85.6 | 108.4, 107.8 | 82.2, 84.0 | 104.5, 104.2 | 73.7, 74.4 % |

A one-sentence prompt gives the list almost no ids of its own, and code writes ids between 32,768 and
65,536 (identifiers, operators with spaces): at 32,768 the third draft of a code run misses and the
policy falls back, so greedy code loses 3 %. At 65,536 greedy code is +5 % and sampled code +7 %; prose
is within noise. On the long agent turns 32,768 was 1 to 2 % ahead of 65,536.

## What this decides

`SGLANG_MLX_MTP_PICK_ROWS=65536` is the `qwen4` preset's default: it wins on short prompts and gives up
1 to 2 % on agent turns against 32,768. `gates.out` (gates, tripwire, deep points, sampled turns) ran on
32,768 before the mix settled the size.

## Deep points on the shipped size (`deep.sh`, `deep.out`, `qwen4-deep64-*.json`)

The 256K recipe, one cold request a depth, 256 sampled tokens, decode tok/s; pass a and b are two servers:

| prompt tokens | 32,768 (one pass) | 65,536, a | 65,536, b |
|--:|--:|--:|--:|
| 1,036 | 77.8 | 112.7 | 77.5 |
| 32,743 | 75.3 | 71.7 | 75.5 |
| 60,255 | 70.9 | 70.9 | 67.8 |
| 120,479 | 64.9 | 71.8 | 66.4 |

Every request sampled its own text and drafts follow the text (pass a's first point drafted unusually
well), so these place the curve and do not compare the two sizes. The README and the charts take the mean
of a and b: 69 tok/s at 120K.
