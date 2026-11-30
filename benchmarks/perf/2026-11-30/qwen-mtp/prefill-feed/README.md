# Qwen3.6-27B draft head: feeding the prompt during prefill (not shipped)

Run 2026-11-30 on `scripts/launch.sh qwen36-27b` (Qwen3.6-27B 4-bit, MTP head, two drafts).

Question: the head's first proposal feeds the hidden states held since prefill. Does that stall the
stream after the first token on a long cold prompt, and does feeding each prefill chunk as it lands
remove the stall?

Arms: `off` = the shipped behaviour, `on` = an experimental `feed_prompt` hook called per prefill
chunk. Rows in `off.jsonl` / `on.jsonl`: two cold prompts of about 26K tokens, then one of 1.2K.

| Prompt | Arm | TTFT s | Gap after first token s | tok/s after first |
|---|---|---|---|---|
| 26.1K | off | 242.5 | 0.108 | 19.9 |
| 26.1K | on | 237.7 | 0.103 | 20.0 |
| 25.9K | off | 230.0 | 0.109 | 21.5 |
| 25.9K | on | 234.7 | 0.103 | 21.6 |
| 1.2K | off | 9.2 | 0.294 | 24.1 |
| 1.2K | on | 9.5 | 0.118 | 25.3 |

Result: no stall at depth in either arm, and the server's per-forward proposing time is 11 ms in
both arms at 26K (about 0.45 s over the whole answer), so the shipped launch does not feed 26K held
positions at the first proposal. The hook moves about 0.17 s on a short prompt (one sample). Not
worth a patch; the code is not in the tree.

Not traced: why the shipped launch holds so little at depth (the draft context evidently restarts
late in a chunked prefill), and why the `qwen36` depth bench saw a 1.4 s first-proposal feed at 27.5K.
