# qwen4 with thinking on, the astropy trio on omp: thinking engages, 2/3 resolved, a third of the turns

`PRESET=qwen4 MODEL_KEY=qwen4 THINKING=on TIMEOUT=900 INSTANCE_IDS="astropy-12907 astropy-14182
astropy-14365" bash evals/swebench/smoke.sh`, omp 18.12.2 at `--thinking high`, output budget 32000, patch
series through 087. `THINKING=on` leaves reasoning to the served chat template: the proxy sends no
`enable_thinking`. Every Qwen4 cell on this rig ran with thinking off, where 8 to 10 of 26 sessions do
not end (issue #60); this is the check that the lane engages before the 26 instances are spent on it.

| Instance | Thinking off, December 15 | turns | s | Thinking off with the cycle interrupt | turns | s | Thinking on | turns | s |
|---|---|--:|--:|---|--:|--:|---|--:|--:|
| `astropy__astropy-12907` | resolved | 52 | 275 | resolved | 129 | 660 | resolved, 504 B | 20 | 326 |
| `astropy__astropy-14182` | fail-to-pass 0/1 | 103 | 539 | fail-to-pass 0/1 | 121 | 689 | no patch, at the cap | 23 | 900 |
| `astropy__astropy-14365` | fail-to-pass 0/1 | 18 | 66 | fail-to-pass 0/1 | 24 | 77 | resolved, 989 B | 26 | 151 |

- **Thinking engages.** 52 of 69 turns carry reasoning (75 %), 835 output tokens a turn against 154 with
  thinking off. Two sessions end on their own with a patch and both resolve.
- **A third of the turns.** 69 turns on the three instances against 173 and 274 in the two thinking-off
  cells. The most a session repeats one call is 1, 3 and 2 times, against 4, 6 and 4 and 8, 4 and 2
  with thinking off; no session is in a cycle of ten turns in any of the three runs.
- **`astropy-14365` gets the second hunk.** Both thinking-off sessions, and the qwen36 and Flint sessions
  on this instance, compile the regex with `re.IGNORECASE` and stop, which fails the target test. With
  thinking on the patch also compares `v.upper() == "NO"`, the upstream change.
- **The session at the cap is reasoning, not cycling.** `astropy-14182` makes 27 calls in 23 turns and
  writes 114,787 characters of reasoning, 44,883 in one turn, with no edit and no test run.
- `python3 evals/swebench/audit_rollouts.py --runs evals/swebench/runs/qwen4-thinking-omp-trio-2026-12-16`:
  three sessions under `localhost-only, no second copies, own temp directory`, no call in any class.

Two of three patches written: the 26-instance cell follows
(`../qwen4-thinking-omp-26inst-2026-12-16/`).

## Files

`predictions.jsonl`, `predictions/`, `scores.jsonl`, `sessions/`, `sandbox/`, `seal.txt`.
