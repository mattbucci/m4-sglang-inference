# Qwen4's draft policy: a refit, an exploring candidate, and what a draft after undrafted steps costs

2026-12-21, M4 Pro 64 GB, SGLang v1.0.1 + 9 patch files (changes through 100), MLX 0.32.4, the `qwen4`
preset on the 256K recipe (`CTX=262208 MEM_FRAC=0.5 CHUNKED=1024`), display asleep for every arm.

The preset's adaptive draft count (`dspark_policy.DraftPolicy`, 0 to 3 drafts a step) decides with a cost
table measured before changes 088 to 100 made the plain step faster, and it never tries more drafts than
its current best count. The candidate (change 101, in the patch with its fields off) is a table refitted
on the preset as shipped plus three fields: `optimism` (try one more draft while it would pay if it were
kept), `backoff` (try less often the further one draft is from paying) and `burst` (a kept try is followed
by another at once).

## 1. The refit (`run.sh`, `fit.py`, `fit.txt`)

Fixed draft counts, greedy, six depths, two runs a depth. ms a forward by verify rows, proposals
(2.5 ms a draft) subtracted:

| prompt tokens | 1 row | 2 rows | 3 rows | 4 rows | one draft pays above |
|--:|--:|--:|--:|--:|--:|
| 479 | 11.6 | 16.7 | 20.1 | 24.1 | 66 % kept |
| 3,799 | 12.4 | 19.6 | 23.1 | 27.4 | 78 % |
| 7,583 | 12.5 | 19.4 | 23.0 | 27.6 | 75 % |
| 30,391 | 12.7 | 20.3 | 24.4 | 28.7 | 80 % |
| 60,792 | 12.9 | 20.8 | 24.9 | 29.1 | 81 % |
| 121,606 | 13.4 | 21.8 | 26.2 | 30.2 | 81 % |

The shipped table (`QWEN4_STEP_MS`) has 13.7 to 15.1 ms in row 1, so it takes one draft to pay above 52 to
57 % kept. The first draft costs 5 to 8 ms of forward plus its proposal; each further one 3.4 to 4.6 ms.

## 2. Served A/B, arms shipped, new, new, shipped (`run.sh`, `compare-*.md`)

new = the refitted table and `{"optimism": 16, "backoff": 10, "burst": true}`. tok/s, mean of the two
mirrored arms:

| | shipped | candidate | |
|---|--:|--:|--:|
| greedy, 479 tokens (same text) | 117.4 | 121.3 | +3.3 % |
| greedy, 7,583 (same text) | 105.5 | 107.9 | +2.2 % |
| greedy, 30,391 (same text) | 97.7 | 103.5 | +6.0 % |
| greedy, 3,799 (other text) | 84.7 | 99.5 | |
| greedy, 60,792 (other text) | 96.2 | 102.1 | |
| greedy, 121,606 (other text) | 81.1 | 72.7 | |
| sampled (temperature 1.0), 479 | 80.6 | 81.9 | +1.6 % |
| sampled, 3,799 | 74.3 | 78.0 and 99.3 | |
| sampled, 7,583 | 74.2 | 76.3 | +2.8 % |
| sampled, 30,391 | 72.9 | 75.1 | +3.1 % |
| sampled, 60,792 | 72.0 | 74.3 | +3.2 % |
| sampled, 121,606 | 69.1 | 71.4 | +3.3 % |
| mix, greedy prose / code | 84.6 / 103.1 | 84.5 / 101.1 | −0.2 / −1.9 % |
| mix, defaults prose / code | 82.7 / 97.8 | 82.1 / 95.6 | −0.7 / −2.3 % |
| omp turns replayed greedy, thinking on (26), median / pooled | 105.2 / 95.1 | 104.0 / 96.5 | −1.2 / +1.5 % |
| omp turns replayed greedy, thinking off (13), median / pooled | 113.1 / 145.6 | 112.4 / 144.9 | −0.6 / −0.5 % |

Greedy text depends on how rows were grouped into forwards (Qwen4's row-grouping noise), so at three
depths the two policies decoded different text and the rows do not compare: at 121,606 tokens the
candidate's first forward led to a text on which the head's first draft is kept 22 % of the time (the
shipped arm's text: 82 %; the text an undrafted request decodes: 98 to 100 %, section 3). Where the text is
the same the candidate is 2 to 6 % faster greedy, and it is 2 to 3 % faster sampled at every depth; it
loses 2 % on the mix's code prompts and is level on replayed agent turns.

In sampled decode neither policy drafts much: 1.02 to 1.26 tokens a forward for the shipped arm (most
forwards undrafted), tries kept 22 to 74 %. The sampled gain is the candidate trying less often.

## 3. Does a draft tried after undrafted steps do worse? (`probe.sh`, `probe_kept.py`, `probe.txt`)

No. Arms with a table under which drafting never pays, so the policy drafts only its try every N steps
(`probe_every` N); `k1` is one fixed draft every step. Drafts kept, greedy:

| arm | 479 | 3,799 | 7,583 | 30,391 | 60,792 | 121,606 | all |
|---|--:|--:|--:|--:|--:|--:|--:|
| k1 (every step) | 99 % | 81 % | 99 % | 95 % | 96 % | 85 % | 93 % |
| every 2nd step | 100 % | 97 % | 100 % | 97 % | 98 % | 92 % | 97 % |
| every 4th step | 100 % | 83 % | 100 % | 98 % | 96 % | 98 % | 96 % |
| every 16th step | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % | 100 % |
| every 4th, chain off | 100 % | 83 % | 100 % | 98 % | 96 % | 98 % | 96 % |

Sampled (three runs a depth, text differs by run), pooled: k1 50 % (62, 75, 74, 48, 33, 26 % by depth),
every 2nd step 46 %, every 4th 39 %, every 16th 51 %, every 4th with the chain off 52 %. A try keeps its
draft as often as a draft in a drafting run; the head is fed correctly through undrafted steps.

What a try costs is the finding. ms a drafting forward costs over the fitted table (an undrafted step at
row 1, a one-draft forward at row 2 + 2.5), greedy:

| arm | 479 | 3,799 | 7,583 | 30,391 | 60,792 | 121,606 |
|---|--:|--:|--:|--:|--:|--:|
| k1 (every step) | 0.2 | 0.5 | 0.1 | 0.4 | 0.1 | 0.3 |
| every 2nd step | 2.1 | 2.2 | 2.0 | 2.8 | 2.7 | 2.8 |
| every 4th step | 3.2 | 3.3 | 3.0 | 3.2 | 3.5 | 3.1 |
| every 16th step | 10.2 | 5.6 | 3.9 | 5.1 | 4.8 | 4.4 |

A draft that follows undrafted steps costs 2 to 5 ms more than the same forward in a drafting run: the
pipelined chain stops for it, the step after it starts unchained, and the head catches up on the rows it
was not fed. So a try every 16 steps is slower than no head even when every try is kept (greedy: 83.6
tok/s against 86.4 plain at 479 tokens, 74.0 against 74.9 at 121,606), and a missed try costs about
10 ms on top. `scripts/bench/draft_policy_sim.py` now charges this (`BREAK_MS`); with it the shipped
policy loses 4.6 % against the best fixed count over its scenarios and the candidate 2.4 % (`sim-break.txt`;
`sim.txt` is the earlier run at a flat 1 ms).

## 4. Agent turns the way omp sends them (`turns.sh`, `compare-turns-*.md`)

omp sends no sampling fields, so the lane decodes with Qwen4's generation config: temperature 1.0, top-k
20, top-p 0.95. Section 2's replays were greedy. Here the same turns go out without sampling fields
(`mtp_head_replay.py --sampling defaults`), three requests a turn, 256 tokens; prompts of 16K tokens
(median). Arms shipped, candidate, no head (`DSPARK_DRAFT=`), no head, shipped; the candidate's mirror
was dropped once it was clear it would not ship as it is. tok/s:

| arm | thinking on (78 requests): median | pooled | tokens a forward | drafts kept | thinking off (39): median | tokens a forward | drafts kept |
|---|--:|--:|--:|--:|--:|--:|--:|
| no head | 85.0, 85.2 | 82.4, 82.4 | 1.00 | | 87.0, 87.8 | 1.00 | |
| shipped | 99.0, 90.8 | 84.1, 84.4 | 1.96, 1.77 | 76 %, 74 % | 102.8, 100.0 | 2.45, 2.62 | 82 %, 86 % |
| candidate | 93.9 | 86.9 | 1.50 | 80 % | 100.6 | 2.23 | 83 % |

Pooled is every timed token over every timed second. With thinking off most of a turn is a tool call
that streams as one piece, so the client's timed window misses it and the pooled rate means little there
(no head read 85.8 and 91.1); the median is the number for those turns.

The head pays on the lane's own decode: 7 to 16 % in the median with thinking on, 14 to 18 % with
thinking off. Pooled over thinking-on tokens it is only 2 % ahead of no head, because of the requests
whose text the head predicts badly (first arm, by the share of a request's drafts kept; no head 11.7 ms a
token):

| drafts kept | shipped: share of tokens | ms a token | undrafted forwards | candidate: share of tokens | ms a token | undrafted forwards |
|---|--:|--:|--:|--:|--:|--:|
| under 65 % | 40 % | 14.2 | 21 % | 35 % | 13.2 | 88 % |
| 65 to 80 % | 24 % | 10.9 | 1 % | 34 % | 11.5 | 61 % |
| 80 % and over | 36 % | 9.3 | 0 % | 31 % | 9.0 | 31 % |

The shipped policy keeps drafting about one token a forward where under 65 % are kept and decodes 20 %
slower than no head there. The candidate stops, but its tries still cost 12 %, and between 65 and 80 % it
stops too (61 % of forwards undrafted) where two or three drafts would pay: its prior has the second
draft kept 62 % of the time after a kept first and the third 34 % after a kept second, and section 1's
greedy fixed-count arms read 70 to 96 % and 60 to 96 %.

## What this decides

Change 101's policy fields stay off (`QWEN4_POLICY = {}`): the candidate is 3 % ahead pooled and level in
the median on the lane's turns, 2 to 3 % ahead on sampled filler prompts, 2 % behind on code prompts. A
policy that ships has to (1) stop on low acceptance and then try rarely, because a try costs 2 to 5 ms
over its forward, and (2) keep two or three drafts where the first is kept 80 % of the time. Both move
with what a draft costs, which `../qwen4-draft-pick/` lowers first.
