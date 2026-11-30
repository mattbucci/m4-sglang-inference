# gemma4-31b memory with the assistant draft loaded (issue #51), 2026-11-30

Same fill as `benchmarks/perf/2026-11-29/pool-sizer/g31-fill.json` (40 distinct prompts of about 4.7K
tokens, four at a time, the preset as shipped), now with the 0.9 GB assistant draft the preset loads by
default (patch 066): peak wired memory 43.4 GB against the 51.8 GB limit, lowest memory level 18
(`g31-draft-fill.json`). The run without the draft peaked at 45.5 GB, level 19, so the two are within
run-to-run spread and the draft does not move the preset's headroom.

## Idle conversations the prefix cache keeps (issue #51 follow-up)

Run 2026-11-30. `probe_interleaved_sessions.py`: N conversations open with their own document one
after another, then each sends a follow-up. A follow-up that hits answers in about a second; one
that misses pays the whole prompt again.

Every prefill chunk leaves a checkpoint in the tree, and a hit needs a checkpoint on the matched
path. With 1024-token chunks a 2.4K prompt holds four snapshot slots (three checkpoints and the end
state), and an admission keeps four slots free, so sixteen slots hold three such conversations.
Past that, a round of conversations evicts each one just before its turn.

Follow-up time to first token, mean (opening in brackets):

| Preset | Slots | Conversations | Shipped before | `--mamba-max-states-per-path 3` |
|---|---|---|---|---|
| gemma4-31b | 16 | 3 x 2.4K | 0.85 s (25.5) | |
| gemma4-31b | 16 | 4 x 2.4K | 23.6 s (23.5) | 1.14 s (24.5) |
| gemma4-31b | 16 | 5 x 2.4K | 23.6 s (23.2) | |
| gemma4-31b | 16 | 3 x 7K | 70.8 s (70.4) | 1.11 s (72.1) |
| gemma4 | 32 | 5 x 2.4K | 0.24 s (4.1) | |
| gemma4 | 32 | 8 x 2.4K | 3.8 s (4.0) | |
| gemma4 | 32 | 9 x 2.4K, three turns | | 0.19 s |
| gemma4 | 32 | 6 x 2.4K sent at once, three turns | 1.0 s | 1.0 s |
| gemma4 | 32 | 4 x 7K sent at once, three turns | | 0.7 s |
| qwen36 | 64 | 8 x 2.4K | 0.17 s (3.3) | |

A cap of two keeps twelve conversations taking turns on gemma4 (0.18 s) but loses third-turn hits
when six are sent at once (5.8 s mean), so the presets use three.

Memory, gemma4-31b with 16 conversations x 3 turns, four at a time (`aux_slot_fill.py --turns 3`):
uncapped (`g31-turns.json`) peak 45.6 GB wired, lowest memory level 13; with the cap as the preset
ships (`g31-turns-cap3.json`) peak 44.1 GB, lowest level 21. Sixteen conversations are past the
cache's capacity of four in both runs, so every follow-up re-prefills (about 190 s per round).

Also seen: `qwen36` logs "Auxiliary-state snapshot holds 0.060 GB, over the 0.031 GB per slot the
pool sizer reserved" (64 slots: 1.9 GB more than planned at full slots).
