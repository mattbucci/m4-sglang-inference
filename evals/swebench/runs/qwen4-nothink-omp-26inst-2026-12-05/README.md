# qwen4 on omp at the card's non-thinking profile (patch 084) — stopped after 2 instances: the loops get worse

Same command and instance list as `../qwen4-omp-26inst-2026-12-05/` with the `qwen4` preset passing
`--sampling-defaults-no-thinking '{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0,
"presence_penalty": 1.5}'` (the boot logs it), so every omp turn (thinking off, no sampling fields) decoded
at Qwen4's recommended non-thinking profile instead of the generation config. Patch 083 kept the MTP head
drafting under the penalty.

| Instance | This cell | Generation-config cell |
|---|---|---|
| `astropy__astropy-12907` | 906 s (cap), empty, 323 turns; one `grep` call 295 times **in a row** | 921 s (cap), empty, 305 turns; top call 17 times, never twice in a row |
| `astropy__astropy-14182` | 639 s, 1,602 B, 90 turns; one `read` 16 times | 162 s, 1,730 B, 51 turns; no call more than twice |

In `astropy-12907` the model sends the same `grep` with the same result 295 times without a word in between.
The penalty cannot reach that: it counts the tokens of one reply (each turn is a new request with an empty
output), while the loop runs across turns; the lower temperature and top-p make each turn's choice more
deterministic, so the repeat is exact. Two instances are not a resolve rate, but both go the wrong way and the
mechanism says the profile cannot fix a cross-turn loop, so the cell stopped here and the preset leaves 084
opt-in (`SAMPLING_NO_THINKING="$QWEN4_NO_THINKING"`).

The run ended at instance 3: the OOM guard (free under 8 GB) killed the server during a 57K-token prompt
that missed the native prefix cache (the session was at 74K, the prefix cache at 7.8 GB). The
generation-config cell's two compactions at 112K (cold 40K prompts) passed under the same limit.

`predictions.jsonl` and `predictions/` hold the two finished instances, `sessions/` their omp sessions;
`launch.log`, `proxy.log`, `rollout.log`, `logs/` are local only.
