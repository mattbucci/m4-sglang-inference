# Qwen4's MTP head: the release's first head, its Dec 7 replacement, and omp-lora's session-tuned head (issue #66)

The `qwen4` preset drafts with the multi-token-prediction head of `Qwen/Qwen4-35B-A3B` (patch 081). The head on
this rig was fetched on Dec 5, before the release replaced it in commit `e45bb952` ("Update MTP weights
(1207)"). The replacement changes all 31 tensors, the routed experts by 0.34 relative RMS: a retrained head.
`wolfiesch/omp-lora` publishes a third, tuned on 389 oh-my-pi sessions of the base model; its report
measures it against the first head.

| Head | Directory under `~/AI/models/mtp-drafts/` | Source |
|---|---|---|
| Dec 5 | `Qwen4-35B-A3B-mtp-1205` | the release before `e45bb952` |
| Dec 7 | `Qwen4-35B-A3B-mtp` (the preset's) | `fetch_qwen4_mtp.py` (pinned to `e45bb952`) |
| omp-tuned | `Qwen4-35B-A3B-mtp-omp-tuned` | `fetch_qwen4_mtp.py --from-mlx wolfiesch/Qwen4-35B-A3B-oQ4e-mtp-tuned --base <Dec 5>` |

omp-lora ships its tuned head inside an oQ4e model; `--from-mlx` takes only its `mtp.*` tensors (0.5 GB by
byte range), dequantizes them to bf16 and takes the routed experts from the bf16 base. Its frozen experts
match the Dec 5 head to 0.10 relative RMS (a 4-bit round trip) and its router matches exactly, so it was
tuned from the same head this rig ran. This is omp-lora's base-model head (`mtp-tuned`), not the
`omp-v3-mtp` head it matched to its LoRA. The server loads every head at 8-bit.

## Replayed omp turns (`scripts/bench/mtp_head_replay.py`, `night14` arms)

One turn per archived session, rebuilt as omp sent it (task, earlier turns and tool results, omp's
captured system prompt, tools and fields), decoded greedily for 256 tokens on the production preset
(adaptive 0 to 3 drafts) with the display asleep. Thinking off: 23 turns of
`evals/swebench/runs/qwen4-omp-allenvs-26inst-2026-12-15/`; thinking on: 26 of
`qwen4-thinking-omp-26inst-2026-12-16/`. Prompts 11.6K to 23.1K tokens. Tokens, forwards and drafted tokens
from the server's lookup-decode line for each request; decode rate from the client's stream.

| Head | Thinking off: tokens a forward | drafted kept | decode tok/s, median | Thinking on: tokens a forward | drafted kept | decode tok/s, median |
|---|--:|--:|--:|--:|--:|--:|
| Dec 5 | 2.03 | 94.3 % | 88.9 | 2.14 | 83.0 % | 87.6 |
| **Dec 7** | **2.80** | 94.0 % | **103.7** | **2.58** | 87.1 % | **98.8** |
| omp-tuned | 2.84 | 93.4 % | 99.3 | 2.38 | 86.0 % | 97.7 |
| Dec 5 again | 2.03 | 94.3 % | 89.1 | 2.14 | 83.0 % | 86.9 |

(`compare-off.md`, `compare-on.md`, the per-turn rows in `<arm>-<off|on>.json`.)

- **Every arm writes the same text** (49 of 49 turns against the first arm), so the heads compare on the same
  tokens, and the repeated Dec 5 arm gives the same counts to the token: acceptance is deterministic here,
  and the decode rate moves 0.2 to 0.8 % between the two Dec 5 arms.
- **The Dec 7 head drafts deeper.** The share of drafted tokens kept barely moves; the adaptive policy
  drafts more per step because more of the second and third drafts land. Per turn it beats the Dec 5 head
  on tokens a forward in 22 of 23 thinking-off turns (decode a median 17 % faster) and 24 of 26 thinking-on
  turns (13 %).
- **The tuned head matches it thinking off and trails it thinking on**, and it decodes slower than the
  Dec 7 head in both. Its gain over the Dec 5 head is the size omp-lora reports (+10 % decode on oMLX).
  The Dec 7 head, which it was not compared with, gives as much without tuning.

## The six-prompt mix and the gates (`mix_gates.sh`)

`draft_mix_decode.py` uses three short prose prompts and three code prompts, 200 tokens each, once greedy and once
with no sampling fields (the checkpoint's thinking profile). Each head ran twice, alternating (Dec 5, Dec 7,
Dec 5, Dec 7), on the preset with the display asleep. Decode tok/s, mean of the two runs:

| Head | Greedy prose | Greedy code | Sampled prose | Sampled code | Mean |
|---|--:|--:|--:|--:|--:|
| Dec 5 | 77.3 | 86.9 | 76.1 | 84.8 | 81.3 |
| Dec 7 | 71.6 | 89.8 | 70.6 | 86.0 | 79.5 |

**On short prose the Dec 7 head is 7 % slower.** It keeps about half its first drafts on some prose prompts
(19 of 38 on the first one). At 1K a one-draft forward costs 21.5 ms against 13.7 ms plain, so a first draft
pays only above 57 % acceptance, and the adaptive policy stops drafting. In two or three of each run's six
prose requests, 121 to 148 of about 180 forwards draft nothing. The Dec 5 head keeps about 60 % on the same
prompts and drafts throughout: no request has more than 15 forwards without a draft. **On code the Dec 7 head
drafts deeper** (77 drafting forwards for 199 tokens against 104) and is 1 to 3 % faster.

The preset keeps the Dec 7 head (`fetch_qwen4_mtp.py` defaults to `e45bb952`). Its gain is 13 to 17 % on omp
turns of 11.6K to 23.1K tokens, the agentic and long-context work the gateway serves, against 2 % lost on the
short mix as a whole.

Every served gate passes on the preset with the Dec 7 head: capabilities 3/3, thinking VERIFIED, and STRONG
on codegen, defaults, sessions, vision and tool edit. Penalties PASS, interleaved sessions keep their code
words, no tracebacks. The quality run (`--no-thinking`, saved as `benchmarks/quality/Qwen4-35B-A3B-mtp.json`)
scores MMLU 74/100, HumanEval 17/20, LAB-Bench 69/175 and needle 3/3. The Dec 5 head's run on the same
command scored 77, 17, 67 and 3/3: within a 100-question MMLU's spread, and greedy text through the
drafting forward depends on Qwen4's row grouping anyway.

## Files

`<arm>-<off|on>.json` (rows: turn, prompt and completion tokens, TTFT, decode rate, text, the server's
counts), `<arm>-<off|on>.out`, `compare-off.md`, `compare-on.md`, `mix_gates.sh`, `mix_gates.txt`,
`mix<n>-<head>.json`, `tool-edit.json`, `penalties.json`, `interleaved.json`. Server logs stay on the rig
(`*.log` is not in git).
