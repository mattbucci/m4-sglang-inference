# Pool sizer: recurrent matrix at float32 (patch 072, issue #51)

Each preset launched as shipped, one short chat request, then the launch log's
first-snapshot check (`Auxiliary-state snapshot holds ...`).

| Preset | Held per slot | Reserved before | Reserved after | Plan's `reserved` | Attention pool |
|---|---|---|---|---|---|
| `qwen36` | 0.060 GB | 0.031 GB | 0.060 GB | 2.21 -> 4.32 GB | 790,540 -> 679,948 tokens |
| `qwen36-27b` | 0.143 GB | 0.073 GB | 0.143 GB | 4.97 -> 9.75 GB | 248,310 -> 169,974 tokens |
| `nemotron-30b` | 0.046 GB | 0.023 GB | 0.046 GB | not logged (explicit pool) | 262,144 (explicit) |

"Before" figures are from earlier launch logs of the same presets
(`../qwen36-capacity-launch.log`, `../../qwen-mtp/prompt-history/default-launch.log`,
`../../../2026-11-29/nemotron-batch/preset-launch.log`).

Cause: the recurrent matrix (Gated DeltaNet in mlx-vlm, Mamba2 in mlx-lm) is
float32 on bf16 checkpoints; the sizer counted it at the weight dtype.

On the new plan, 40 distinct 2.4K prompts four at a time (`aux_slot_fill.py`),
then the validator:

| Preset | Peak wired | Lowest `memorystatus_level` | Validator |
|---|---|---|---|
| `qwen36-27b` | 33.5 GB | 49 | 3/3 |
| `qwen36` | 39.7 GB | 39 | 3/3 |

`qwen36` with eight conversations of 2.4K taking three turns at once: follow-ups
1.2 s mean, 1.38 s worst, against 12.3 s for the opening turn; code words 8/8
(`qwen36-sessions-8c.json`).
