# flint (oQ8e), omp with thinking left to the chat template, 64K, sealed: 2/3 patches, two sessions end on their own

The lane smoke of `../flint-oQ8e-omp-ilast-64k-sealed-2026-11-09/` (oQ8e as `flint`, CTX=65536 with a
65536-slot pool, chunk 1024, omp 18.12.2 with its default tool set minus the web tools, the proxy moving
`i` last in every tool schema, 1200 s per instance, the first three instances) with one change: the proxy
does not force `enable_thinking=false`, so Flint thinks as its template has it (`THINKING=on`), and the
output budget is 16,384 tokens instead of 4,096. SGLang v1.0.0 with the patch series through 085, the
copy seal (`sandbox/`).
`PRESET=flint CTX=65536 MAX_TOTAL_TOKENS=65536 EXTRA_LAUNCH="--chunked-prefill-size 1024" THINKING=on OUTPUT_BUDGET=16384 TIMEOUT=1200 INSTANCES=3 bash evals/swebench/smoke.sh`

## Result

| # | Instance | Wall | Diff | Turns | Tools | Tool errors | Thinking | Ending |
|---|----------|-----:|-----:|------:|-------|------------:|---------:|--------|
| 1 | `astropy__astropy-12907` | 719 s | 504 B | 32 | bash 20, read 8, edit 4, write 2 | 4 | 79K chars | ended its turn; the patch is the upstream change (`= right` in `_cstack`) |
| 2 | `astropy__astropy-14182` | 1206 s (cap) | 0 B | 41 | bash 32, read 10 | 1 | 82K chars | still reading at the cap, no edit |
| 3 | `astropy__astropy-14365` | 140 s | 617 B | 15 | read 4, edit 4, grep 3, bash 3, glob 1 | 1 | 12K chars | ended its turn; the regex half of the upstream change (`re.IGNORECASE`) |

Against the same smoke with thinking off (124, 114 and 126 turns, every instance at the cap, one patch):

- **Two of three sessions end on their own**, in 12 and 2.3 minutes. With thinking off none did: Flint
  read the code in `sed -n` windows until the cap.
- **A turn does more.** 15 to 41 turns a session against 114 to 126, with a comparable number of calls
  that change something.
- Instance 2 still runs to the cap without an edit, so the runaway session is rarer, not gone.

The local scorer cannot build astropy, so nothing here is scored (`scores.jsonl`: install_fail). No call
names a second copy (`audit_rollouts.py`).
