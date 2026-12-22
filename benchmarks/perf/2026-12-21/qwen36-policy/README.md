# qwen36's draft policy on agent turns (#72)

2026-12-21, M4 Pro 64 GB, SGLang v1.0.1 + 9 patch files, the `qwen36` preset (32K) with the short
draft pick over 65,536 ids (`../qwen36-draft-pick/`).

## 1. What a drafting forward costs (`run.sh`, `fit.txt`, `fit-table.json`)

`decode_ab` greedy at fixed draft counts, two runs a depth, ms a token:

| prompt tokens | no drafts | one draft | two drafts | three drafts |
|--:|--:|--:|--:|--:|
| 479 | 9.43 | 7.96 (90 % kept) | 6.67 (92 %) | 7.77 (68 %) |
| 3,799 | 9.83 | 8.44 (87 %) | 7.12 (90 %) | 8.26 (70 %) |
| 7,583 | 10.20 | 8.63 (91 %) | 7.29 (93 %) | 8.08 (74 %) |
| 30,391 | 12.30 | 12.04 (73 %) | 12.87 (58 %) | 14.50 (47 %) |

The display was awake (input idle, GPU 0 % busy) for the first two arms.

## 2. Profiles and replayed policies (`profile-turns.jsonl`, `sim.py`, `sim.txt`)

Three fixed drafts, `SGLANG_MLX_LOOKUP_PROFILE`, on qwen36's own omp turns (one a session, 256 tokens,
15K-token prompts; thinking on and off, greedy once and the way omp sends them twice): 24,452 positions.
The first draft is kept 78 % of the time, the second after a kept first 73 %, the third 72 %; the
shipped policy starts from the mix's 85 % and 76 %.

Replayed with the fitted costs (`draft_policy_sim.py`'s break cost included), against no drafts:

| policy | greedy on | sampled on | greedy off | sampled off |
|---|--:|--:|--:|--:|
| shipped (adaptive, up to two) | +5.0 % | +2.0 % | +4.5 % | +2.7 % |
| adaptive, up to one | +5.8 % | +2.4 % | +4.9 % | +2.5 % |
| refitted table and prior, up to one | +6.0 % | +3.4 % | +5.4 % | +2.9 % |
| one draft every step | +7.5 % | +5.6 % | +6.8 % | +4.4 % |
| best fixed count a request | +8.7 % | +6.5 % | +9.2 % | +6.8 % |
| drafting exactly what is kept | +32.6 % | +31.1 % | +33.3 % | +30.5 % |

One draft every step is 1.6 to 3.5 % faster than the shipped policy here (tok/s ratio, `sim.txt`);
refitting the table and prior moves the adaptive policy by up to 2 points.

The break cost (what a drafting forward costs extra after undrafted steps) was measured on Qwen4, not on
qwen36, and one fixed draft never pays it. `sim-break.txt` scales it; the lead of one fixed draft over
the shipped policy:

| break cost | greedy on | sampled on | greedy off | sampled off |
|---|--:|--:|--:|--:|
| as on Qwen4 | 2.3 % | 3.5 % | 2.1 % | 1.6 % |
| half | 1.9 % | 2.8 % | 1.7 % | 1.0 % |
| none | 1.5 % | 2.2 % | 1.2 % | 0.2 % |

So the replay gives the sign, not the size: 0.2 to 3.5 %, against an A/B noise floor of about 1 %.
Short prompts favour two drafts (section 1), so `ab.sh` serves both on the turns and the six-prompt mix,
and its result decides. (Its header comment and commit b7a2564 quote the lead as 2.4 to 3.6 %; the
figures here are the right ones.)
