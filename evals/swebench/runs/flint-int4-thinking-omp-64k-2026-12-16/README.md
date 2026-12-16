# Flint int4 with thinking on, three astropy instances on omp: the same two patches as oQ8e, in a third of the session time

`PRESET=flint MODEL=RecursiveSI/flint-int4 CTX=65536 MAX_TOTAL_TOKENS=65536
EXTRA_LAUNCH="--chunked-prefill-size 1024" THINKING=on OUTPUT_BUDGET=16384 TIMEOUT=1200
INSTANCE_IDS="astropy-12907 astropy-14182 astropy-14365" bash evals/swebench/smoke.sh`, omp 18.12.2 with
its nine tools, patch series through 087, every test environment built, sealed. The command of
`../flint-oQ8e-thinking-omp-26inst-2026-12-15/` on the 4-bit checkpoint (22.6 GB against oQ8e's 42.3 GB),
on that cell's first three instances. The only int4 smoke before this one
(`../flint-int4-omp-ilast-64k-sealed-2026-11-12/`) ran with thinking forced off and wrote no patch.

## Result

| Instance | oQ8e (the cell of December 15) | s | int4 | s |
|---|---|--:|---|--:|
| `astropy__astropy-12907` | resolved, 504 B | 886 | resolved, the same patch | 312 |
| `astropy__astropy-14182` | at the cap, 1,331 B, fail-to-pass 0/1 | 1200 | at the cap, no patch | 1200 |
| `astropy__astropy-14365` | own end, 617 B, fail-to-pass 0/1 | 752 | own end, the same patch | 165 |

Two of three sessions end on their own with a patch, as on oQ8e, and both patches are oQ8e's byte for
byte: the upstream one-line fix for `astropy-12907` and the same miss on `astropy-14365`.

| | oQ8e, the same three sessions | int4 |
|---|--:|--:|
| Assistant turns | 128 | 122 |
| Output tokens | 85,485 | 57,275 |
| Turns with a reasoning block | all | all |
| Test runs | 11 | 9 |
| Decode in the serve log, tok/s | 45 | 60 |

(`session_stats.py <run> --instances`; the oQ8e column is those three rows of its cell. The decode rate is
the mean of the scheduler's `gen throughput` lines over each run, at 30K to 49K of context.)

- **int4 engages with thinking on.** The question of issue #61: the November smoke's 0/3 was the
  thinking-off lane, in which neither checkpoint ends a turn.
- **The two sessions that end are 2.8 and 4.6 times shorter**: fewer tokens written (18,359 against
  29,290, and 8,630 against 27,030) at a third more tokens a second.
- `astropy-14182` reaches the cap on both checkpoints. int4 makes no `edit` call there: 66 `bash`
  calls (`grep`, `sed -n` windows) and 5 `read` over 69 turns, 30K output tokens.
- `edit`: 3 of 5 calls rejected, all for a body with no `[PATH#HASH]` header line, as on oQ8e.

Three instances say that the lane works, not which checkpoint resolves more. That takes the 26-instance
cell.

## Seal

`python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/flint-int4-thinking-omp-64k-2026-12-16`:
three sessions under `localhost-only, no second copies`; one network call (`astropy-14365`), refused.

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/`, `seal.txt`.
