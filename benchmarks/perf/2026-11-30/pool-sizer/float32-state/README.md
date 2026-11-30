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

Not run: capability gates (the change moves only the pool token count) and a
64-slot fill on the new plan.
