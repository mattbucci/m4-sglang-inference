# qwen4 bring-up: Qwen4-35B-A3B on the MLX native cache path

`mlx-community/Qwen4-35B-A3B-4bit` (32 GB: 19.6 GB backbone, 12 GB n-gram table, 0.9 GB vision
tower), `scripts/launch.sh qwen4` from the `sglang-0523-qwen4` env (mlx-lm
ml-explore/mlx-lm#2141 head `9e1accb`), patches 077 and 078. Display asleep for every timed arm.

## Gates (preset defaults, one submission)

| Gate | Result |
|------|--------|
| `validate_chat_template.py` | PASS (thinking toggle, no doubled BOS, generation config) |
| `validate_capabilities.py` | 3/3 (basic, tool call, thinking) |
| `probe_thinking.py` | THINKING VERIFIED |
| `probe_codegen.py` | STRONG (8/8) |
| `probe_defaults.py` | STRONG (8/8, the checkpoint's generation config) |

Before patch 078 the thinking reply came back whole in `reasoning_content`: `</think>` is a special
token in this tokenizer and `skip_special_tokens` removed it before the `qwen3` parser ran.

Plain mlx-lm on the same checkpoint (`stream_generate`, greedy, 400 tokens after a 35-token
prompt): 59.7 tok/s, peak 32.4 GB.

## Early submission (`parts_ab.sh`)

Greedy, 256 tokens, two runs per arm, mirrored order, native prefix cache off.

| Arm | 948 tokens | 7,583 tokens |
|-----|-----------:|-------------:|
| one submission, a | 52.9 tok/s | 47.6 |
| five parts, a | 60.2 | 54.4 |
| five parts, b | 59.7 | 54.3 |
| one submission, b | 52.9 | 48.0 |

+13.4 % at 1K, +13.7 % at 7.6K; every arm returns the same text at each depth (`text_shas`).
The preset now submits in five parts.

## Tripwire arm (`bench_regression.sh arm qwen4`)

64 output tokens, `CTX=36000 MEM_FRAC=0.45 SGLANG_MLX_CACHE_LIMIT_GB=2`, native prefix cache off.

| Submission | 1K | 8K | 32K | TTFT @32K |
|------------|---:|---:|----:|----------:|
| one | 46.9 tok/s | 39.6 | 38.4 | 50.4 s |
| five parts (baseline) | 53.1 | 46.1 | 43.6 | 51.5 s |

Runs: `benchmarks/regression/qwen4-20261204T213402.json` (one submission) and
`qwen4-20261204T214453.json` (five parts, saved to `benchmarks/baselines.json`).
