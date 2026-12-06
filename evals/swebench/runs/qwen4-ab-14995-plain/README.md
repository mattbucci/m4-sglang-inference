# qwen4, astropy__astropy-14995 alone, MTP head off (`DSPARK_DRAFT=`)

One rollout of the instance that looped to the 900 s cap in `../qwen4-omp-26inst-2026-12-05/` (the same
`sed -n '523p'` read 200 times), on the same command and server build with `INSTANCE_IDS=astropy__astropy-14995`.

Result: finished in 435 s, 1,307 B patch, 53 turns, no call repeated more than twice; 47.7 tok/s pooled decode.
The MTP arm (`../qwen4-ab-14995-mtp/`) finished in 264 s with a 649 B patch, 60 turns, 67.4 tok/s. Neither arm
loops, so the cell's loop on this instance is a sampled rollout, not the draft path.
