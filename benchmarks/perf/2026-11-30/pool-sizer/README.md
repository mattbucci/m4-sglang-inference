# gemma4-31b memory with the assistant draft loaded (issue #51), 2026-11-30

Same fill as `benchmarks/perf/2026-11-29/pool-sizer/g31-fill.json` (40 distinct prompts of about 4.7K
tokens, four at a time, the preset as shipped), now with the 0.9 GB assistant draft the preset loads by
default (patch 066): peak wired memory 43.4 GB against the 51.8 GB limit, lowest memory level 18
(`g31-draft-fill.json`). The run without the draft peaked at 45.5 GB, level 19, so the two are within
run-to-run spread and the draft does not move the preset's headroom.
