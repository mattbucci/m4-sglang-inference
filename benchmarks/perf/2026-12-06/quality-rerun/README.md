# Quality-table rerun after three eval fixes (issues #54, #53, #23, #24)

`sweep.sh <arm.sh> [spec ...]` serves each preset on port 23340 and runs `eval_and_chart.py`; sections whose
cache check still passes are reused. `summary.txt` is the run log.

| Fix | Effect |
|---|---|
| Needle haystack covers each length (was capped at 4,500 characters) | prompts of about 940 / 3,670 / 14,600 tokens; 3/3 on every model rerun |
| Chat-mode HumanEval picks the indentation that compiles | Gemma 4 26B 12/20 to 20/20, Gemma 4 31B 10/20 to 18/20 |
| `--mc-max-tokens 4096` and `no_answer` counts | Flint LAB-Bench 9/175 to 24/175 with 131 unanswered (24 of 44 answered right); Nemotron 23/175 to 35/175 with 99 unanswered |
| `--also-chat-humaneval` | Nemotron 2/20 base completion, 19/20 chat |
| A needle miss keeps its reply; one retry with reasoning on | Qwen4 (`--no-thinking`) declines the needle as a prompt injection at all three lengths, answers 3/3 with reasoning on |

`gemma4-he-chat-replies.json` (`he_chat_dump.py`) holds the Gemma 4 26B chat replies that the earlier
extractor failed. The first pass stopped at qwen3-moe: five older presets' weights were not on disk. They ran one at a time
afterwards (download, eval, tripwire arm, delete) and append to `summary.txt`; LAB-Bench now completes on
qwen35 and qwen35-9b-8bit (75/175 each).
