# Sessions gate (`probe_sessions.py`, issue #51)

Four conversations of about 6K tokens, three turns, a round at a time; a
follow-up must answer within a quarter of the opening turn's mean.

| Preset | Opening mean | Worst follow-up | Verdict |
|---|---|---|---|
| `gemma4-31b` | 133.6 s | 3.61 s | STRONG |
| `gemma4` | 17.5 s | 0.83 s | STRONG |
| `qwen36` | 18.2 s | 0.86 s | STRONG |
| `qwen36-27b` | 133.2 s | 2.9 s | STRONG |
| `gemma4-31b`, `AUX_PATH_STATES=` (control) | 126.2 s | 101.4 s | WEAK |

Code words correct on every row. The gate ran standalone against each preset,
not through `probe_all.sh`.
