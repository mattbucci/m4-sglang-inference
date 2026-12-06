# qwen4, astropy__astropy-14995 alone, MTP head on (preset default)

One rollout of the instance that looped to the 900 s cap in `../qwen4-omp-26inst-2026-12-05/` (the same
`sed -n '523p'` read 200 times), on the same command and server build with `INSTANCE_IDS=astropy__astropy-14995`.

Result: finished in 264 s, 649 B patch, 60 turns, no call repeated more than twice; 67.4 tok/s pooled decode.
The plain arm (`../qwen4-ab-14995-plain/`) finished in 435 s with a 1,307 B patch, 53 turns, 47.7 tok/s.
