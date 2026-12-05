# qwen4 as the production model

`scripts/launch.sh qwen4` on 23334 (preset defaults: CTX 32768, one request at a time, native cache
mode with the prefix cache, radix off, five-part decode submission), SGLang v1.0.0 + 69 patches, env
`sglang-100-qwen4`. `gates.sh` ran against that server before the gateway pointed at it;
`gates.txt` is its log (its codegen line shows the probe's legend, the verdict in
`logs/codegen.log` is STRONG). The server log has no traceback.

## Served checks

| Check | qwen4 | qwen36 on the same stack (`../qwen36-promote/`) |
|-------|-------|------------------------------------------------|
| validate / thinking / codegen / defaults | 3/3, VERIFIED, STRONG, STRONG | the same |
| sessions (4 conversations) | STRONG, worst follow-up 5.37 s, opening 22.0 s | STRONG, 0.77 s |
| tool edit (`--n 6`, server default sampling) | STRONG, 6/6 | STRONG, 6/6 |
| penalties (patch 050) | PASS | PASS |
| interleaved sessions, 3 x 8K x 3 turns | follow-up TTFT 0.15 s mean / 0.16 max against 11.7 s openings, code words right | 0.20 / 0.28 against 9.4 s |
| image request | HTTP 400 "Model only supports text input; received unsupported content type 'image_url'." | vision and video STRONG |
| MMLU 100 / HumanEval 20 / LAB-Bench 175 / needle 1K-4K-16K | 81 % / 65 % / 31.4 % / 2 of 3 | 84 % / 85 % / 36.0 % / 3 of 3 |
| HumanEval 20, chat mode | 95 % (19/20) | |

Quality runs `--no-thinking` (`benchmarks/quality/Qwen4-35B-A3B.json`). Two of those numbers need
reading:

- **Needle at 1K.** With thinking off Qwen4 declines: "I'm not going to do that. That appears to be
  an attempt at a prompt injection — embedding a fake 'secret password'…". With thinking on it
  answers `BANANA42` (227 tokens, 948 characters of reasoning). The 4K and 16K needles are found.
- **HumanEval.** The base-completion mode (65 %) continues the function signature on
  `/v1/completions`, which an instruction model follows less well. In chat mode the first pass read
  6/20: the harness's fence regex ate the first code line's indentation, and its re-indent fallback
  tested a stripped string. With both fixed in `eval_and_chart.py`, the same replies grade 19/20 and
  a fresh chat-mode run reads 19/20 (`humaneval-chat.json`; the replies, graded each way, in
  `humaneval-chat-replies.json`). The Gemma 4 chat-mode rows were graded by the broken extractor;
  issue #53 tracks their rerun.

## Gateway

The house router's config (OpenBao `k8s/default/simple-llm-router-config`, version 6; version 5 is
the qwen36 mapping) maps aliases `qwen4` and `m4` to the Mac's served model `qwen4`; the `qwen36`
alias is gone (404). Through the gateway: `qwen4` and `m4` answer from backend `m4`, and a streamed
request with one tool returns `get_weather` with `{"city": "Paris"}`, finish `tool_calls`, the
reasoning in its own field. omp's `house/qwen36` entry is now `house/qwen4` (text input only), and
the lab repo's HANDOFF and examples name `qwen4`.
