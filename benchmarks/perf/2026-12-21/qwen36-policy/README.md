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

## 3. One draft every step, served (`ab.sh`, `ab.out`, `compare-*.md`)

Mirrored arms ship1, fix1a, fix1b, ship2; no tracebacks, display asleep throughout. Median tok/s on the
turns, the six-prompt mix below:

| | shipped policy | one draft every step | change |
|---|--:|--:|--:|
| turns, greedy, thinking on (26) | 96.8, 96.2 | 99.4, 99.5 | +3.1 % |
| turns, greedy, thinking off (26) | 100.1, 99.5 | 99.8, 99.8 | 0 |
| turns, sampled, thinking on (52) | 91.8, 90.9 | 93.6, 93.5 | +2.4 % |
| turns, sampled, thinking off (52) | 95.3, 94.9 | 96.9, 96.5 | +1.7 % |
| mix, greedy prose | 119.5, 120.0 | 117.1, 117.2 | -2.2 % |
| mix, greedy code | 143.3, 143.2 | 126.8, 126.8 | -11.5 % |
| mix, sampled prose | 106.6, 107.1 | 108.3, 108.9 | +1.6 % |
| mix, sampled code | 131.0, 133.4 | 122.6, 122.7 | -7.2 % |

Pooled greedy turns gain 1.1 and 1.4 %. Pooled sampled turns move by up to 5 % between repeats of one arm
and settle nothing. One fixed draft does not become the default: short code loses more than turns gain.

## 4. At least one draft (`sim_floor.py`, `sim-floor.txt`, `floor.sh`)

The adaptive policy with a floor of one draft replays level with one fixed draft on the turns (96.4,
94.5, 96.1 and 93.8 tok/s against 96.3, 94.4, 96.3 and 93.8) and can still use two on code. `floor.sh`
serves it (`SGLANG_MLX_QWEN36_DRAFT_POLICY={"probe_every":1}`) on the turns, the mix and `decode_ab` to 30K.

Served, mirrored ship1, floora, floorb, ship2 (`floor.out`, `floor-compare-*.md`); no tracebacks, display
asleep, no undrafted forwards in the floor arms. Median tok/s on the turns:

| | shipped policy | at least one draft | change |
|---|--:|--:|--:|
| turns, greedy, thinking on (26) | 96.4, 96.4 | 99.0, 99.3 | +2.9 % |
| turns, greedy, thinking off (26) | 99.8, 100.0 | 99.0, 99.1 | -0.9 % |
| turns, sampled, thinking on (52) | 90.6, 91.9 | 93.9, 93.8 | +2.8 % |
| turns, sampled, thinking off (52) | 95.2, 94.2 | 97.1, 95.8 | +1.8 % |
| mix, greedy prose | 120.1, 120.2 | 120.1, 120.0 | 0 |
| mix, greedy code | 142.8, 142.7 | 143.1, 142.6 | 0 |
| mix, sampled prose | 110.5, 107.2 | 107.3, 109.2 | -0.6 % |
| mix, sampled code | 128.0, 130.0 | 134.6, 131.9 | +3.3 % |
| decode_ab, 479 tokens | 134.5, 133.5 | 136.8, 137.3 | +2.3 % |
| decode_ab, 7,583 tokens | 123.1, 123.3 | 123.7, 123.4 | +0.3 % |
| decode_ab, 27,823 tokens | 83.8, 83.8 | 91.9, 91.8 | other text |

## 5. The same turns with the same text (`same_text.py`, `floor-same-text.txt`)

qwen36's greedy text depends on which rows are decoded together, so a policy that drafts at other steps
writes other text, and easier text decodes faster. The 27,823-token point compares two different texts:
its +9.6 % says nothing about the policy. On the greedy turns whose text is one in all four arms:

| | turns | speed over the turns | median turn | worst | best |
|---|--:|--:|--:|--:|--:|
| at least one draft, thinking on | 12 | +1.0 % | +0.6 % | -4.9 % | +10.1 % |
| at least one draft, thinking off | 15 | -0.4 % | -0.3 % | -6.4 % | +13.1 % |
| one draft every step (section 3), thinking on | 12 | +1.2 % | +0.1 % | -4.2 % | +11.2 % |
| one draft every step (section 3), thinking off | 15 | -0.2 % | +0.5 % | -6.3 % | +14.0 % |

So most of the greedy medians' gain on turns, here and in section 3, is text. The floor holds the
short prompts that one fixed draft loses, but its gain on turns is not shown to be over 1 %.
The turns here are 10K to 21K tokens; section 6 runs deeper ones.

## 6. Deeper turns, and the decision (`deep.sh`, `deep.out`, `deep-compare-*.md`, `deep-same-text.txt`)

41 deeper turns of the same sessions (a 42nd is past the 32K context and is refused), greedy, mirrored
ship1, floora, floorb, ship2; no tracebacks, display asleep, GPU 0 % busy before every arm. Turns whose
text is one in all four arms:

| | turns | speed over the turns | median turn | worst | best |
|---|--:|--:|--:|--:|--:|
| at least one draft, thinking on | 17 of 41 | +0.6 % | +0.3 % | -9.2 % | +6.4 % |
| at least one draft, thinking off | 20 of 41 | +1.2 % | +0.5 % | -8.2 % | +19.5 % |

Over all 41 turns the medians are 87.0, 87.0 against 90.8, 90.8 tok/s with thinking on and 88.9, 89.3
against 88.4, 88.2 off: other text, as in section 5.

The gain is about the 1 % noise floor at both depths, so the shipped policy stays: adaptive, up to two
drafts, no minimum. `SGLANG_MLX_QWEN36_DRAFT_POLICY` stays available for later arms. Sampled turns were
not run at depth: their texts differ in every arm.
