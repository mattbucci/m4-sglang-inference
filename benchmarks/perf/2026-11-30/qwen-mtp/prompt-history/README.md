# Qwen3.6-27B draft head: the prompt is fed during prefill (patch 071)

Run 2026-11-30 on `scripts/launch.sh qwen36-27b` (Qwen3.6-27B 4-bit, MTP head, two drafts).

Before the patch a prompt whose final prefill chunk was short (63 tokens or fewer in these runs)
kept all of its hidden states for the head's first proposal, which fed the whole prompt after the
first token was out. Longer final chunks restarted the head's context, so they showed no stall
(`../prefill-feed/`, random-word prompts whose final chunks were 1.3K to 1.5K tokens).

Stall after the first token, chat requests (`short-tail-shipped-launch.log`, `default-short-tail.jsonl`):

| Prompt tokens | Final chunk | Gap before patch s | Gap with patch s |
|---|---|---|---|
| 2,089 | 41 | 0.45 | 0.09 |
| 2,091 | 43 | 0.42 | 0.09 |
| 4,117 | 21 | 0.72 | 0.09 |

Decode over 256 greedy tokens on repo text (`last-chunk.json` = `SGLANG_MLX_MTP_PROMPT_HISTORY=0`,
`whole-prompt.json` = the patch; the 27.5K prompt's final chunk is 25 tokens):

| Prompt tokens | Before tok/s | With patch tok/s | TTFT before / with s |
|---|---|---|---|
| 1,034 | 24.9 | 26.7 | 8.5 / 8.1 |
| 7,017 | 25.4 | 25.7 | 58.2 / 58.8 |
| 27,481 | 18.9 | 25.9 | 191.1 / 193.1 |

Tokens kept are the same in both arms (162 of 185 drafted at 27.5K); the server's proposing time
per drafting forward at 27.5K is 50.9 ms before (one 3.7 s feed spread over 93 forwards) and 11.7 ms with the patch.

Gates on the patched default (`default-launch.log`): validator 3/3, codegen STRONG, three
3K-token conversations taking turns keep their cache hits (follow-up TTFT 0.69 s, opening 25.3 s)
and their code words, also when sent at once.
