# The README's deep decode points on the current stack

One cold request a depth, 256 sampled tokens, display asleep, on SGLang v1.0.1 with every change to 098.

## Qwen4, production, to 120K (`run.sh`, `qwen4.json`, `driver-1.txt`)

The 256K recipe (`CTX=262208 MEM_FRAC=0.5 CHUNKED=1024`), MTP head and decode kernels as the preset sets them:

| Prompt tokens | Decode tok/s | Prefill tok/s | TTFT |
|--:|--:|--:|--:|
| 1,036 | 75.9 | 582 | 1.8 s |
| 32,743 | 74.7 | 625 | 52 s |
| 60,255 | 64.5 | 516 | 117 s |
| 120,479 | 50.0 | 431 | 280 s |

`benchmarks/perf/2026-12-05/qwen4-deep/` read 46.6 tok/s at 60,255 tokens and 39.0 at 120,479 on the same
recipe, before the decode kernels (changes 086 to 097). Wired memory peaked at 37.0 GB. The 1K row is the
first request after boot.

## Flint int4, the published-comparison ladder to 128K (`run_flint.sh`, `flint-int4.json`, `driver-flint.txt`)

One slot, radix cache off, `CTX=131136 MEM_FRAC=0.5`, with the expert kernels (change 098):

| Prompt tokens | 1,093 | 2,180 | 4,336 | 8,578 | 17,234 | 32,811 | 64,993 | 129,873 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Decode tok/s | 109.9 | 108.2 | 105.4 | 96.8 | 87.0 | 76.6 | 58.2 | 38.9 |
| Prefill tok/s | 940 | 929 | 930 | 878 | 733 | 597 | 454 | 304 |

`benchmarks/perf/2026-11-10/flint/quiet/` read 102.5 to 37.5 tok/s on the same sweep. Wired memory 29.1 GB.

The first run of this ladder (`flint-int4-desktop-busy.json`, in `driver-1.txt`) began with the desktop in
use: display awake, 0 s of input idle, GPU 67 % busy. It read 99.2 / 106.9 / 90.0 / 94.4 tok/s over the
first four depths and is kept only as that record.

## Files

`run.sh`, `run_flint.sh`, `driver-1.txt`, `driver-flint.txt`, `qwen4.json`, `flint-int4.json`,
`flint-int4-desktop-busy.json`. Logs stay on the rig.
