#!/bin/bash
# Unified model launcher for SGLang MLX on Apple M4 Pro
#
# Usage:
#   ./scripts/launch.sh <model> [options]
#   ./scripts/launch.sh devstral
#   ./scripts/launch.sh coder-30b --context-length 16384
#   ./scripts/launch.sh devstral --context-length 262144 --kv-cache fp8
#   ./scripts/launch.sh devstral --context-length 262144 --kv-cache turboquant
#   MODEL=/path/to/weights ./scripts/launch.sh coder-next
#   MODEL=mlx-community/flint-oQ6e ./scripts/launch.sh flint
#
# Models:
#   devstral       Devstral-24B 4-bit (32K context, best all-round)
#   coder-30b      Qwen3-Coder-30B MoE 4-bit (32K, best throughput)
#   coder-next     Qwen3-Coder-Next-80B MoE 4-bit (8K, largest model)
#   gemma4         Gemma 4 26B MoE 4-bit (4K)
#   gemma4-31b     Gemma 4 31B 4-bit (32K)
#   qwen35         Qwen3.5-27B DeltaNet 4-bit (32K)
#   qwen35-9b-8bit Qwen3.5-9B DeltaNet 8-bit (32K, smaller+higher-precision)
#   qwen36         Qwen3.6-35B-A3B-4bit MoE+DeltaNet+VL (sister-team flagship)
#   qwen36-27b     Qwen3.6-27B-4bit Dense DeltaNet+VL (new — no MoE variant)
#   flint          Recursive Flint 40B-A2.5B MoE coding agent (oMLX oQ8e, 32K)
#
# --kv-cache <mode> is accepted for CLI compatibility and not passed on: the
# MLX backend stores KV in the attention compute dtype, and SGLang 1.0 rejects
# kv-cache dtypes it cannot honor.
#
# SAMPLING_FALLBACK: JSON sampling defaults for a checkpoint that ships no
# generation_config.json (patch 041). The server fills them into the chat
# request fields a client leaves unset; a checkpoint that ships the file
# keeps its own. SAMPLING_FALLBACK= (empty) leaves the OpenAI defaults.
#
# SAMPLING_NO_THINKING: JSON sampling defaults for a chat request that turns
# thinking off and sends no sampling field (patch 084), in place of the
# generation config; for a card whose non-thinking profile differs (qwen4).
# SAMPLING_NO_THINKING= (empty) leaves the generation config.
#
# TEMPLATE_KWARGS: JSON chat-template kwargs the server applies to every request
# (--default-chat-template-kwargs); a request's own kwargs win key by key.
# TEMPLATE_KWARGS= (empty) passes none.

set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SCRIPT_DIR/common.sh"

# Capture genuine env-var overrides BEFORE we apply any script-level
# defaults. Without this split, the line below that does
# `MAX_RUNNING="${MAX_RUNNING:-8}"` materializes the default into the
# shell variable, so the later ENV_MAX_RUNNING capture (~line 223)
# reads "8" and applies it as if the user had set it — silently
# overriding whatever the preset chose. Same bug existed for CTX and
# CHUNKED; capturing here keeps preset values intact when the user
# didn't actually pass an env var.
ENV_CTX="${CTX:-}"
ENV_MAX_RUNNING="${MAX_RUNNING:-}"
ENV_CHUNKED="${CHUNKED:-}"

# --- Defaults (overridden by model preset, then env vars, then CLI flags) ---
MODEL="${MODEL:-}"
TOKENIZER=""
CTX="${CTX:-32768}"
MAX_RUNNING="${MAX_RUNNING:-8}"
# Auxiliary-state checkpoint budget for hybrid presets (DeltaNet/Mamba2
# state, Flint's windowed KV): slots in the MLX auxiliary-state pool, shared
# by live requests and every radix checkpoint (one per prefill chunk, the
# prompt-side tracked state, the end state). Unset, SGLang sizes the pool at
# 4 x MAX_RUNNING, so a single-user server keeps four checkpoints in the
# whole tree and a 52K prompt evicts its own chunk states before the next
# turn. A slot is ~154 MB on Qwen3.8-27B, ~64 MB on Qwen3.6-35B-A3B, filled
# lazily. AUX_SLOTS= (empty) restores the upstream sizing.
AUX_SLOTS="${AUX_SLOTS-64}"
HYBRID_AUX=0
# AUX_PATH_STATES (--mamba-max-states-per-path): the most checkpoints one
# conversation's path keeps in the tree; the shallowest go first. The Gemma
# presets set 3, since their slots are large (0.78 GB on gemma4-31b) and few,
# and a 1024-token prefill chunk leaves one each: uncapped, sixteen slots hold
# three 3K conversations or one 9K one. Two loses hits when requests overlap.
AUX_PATH_STATES="${AUX_PATH_STATES-}"
CHUNKED="${CHUNKED:-4096}"
# Generation config of the Qwen3 and Qwen3.5 base models (Qwen/Qwen3-32B,
# Qwen/Qwen3-30B-A3B, Qwen/Qwen3.5-27B), for conversions that dropped it.
QWEN3_SAMPLING='{"temperature": 0.6, "top_p": 0.95, "top_k": 20}'
# Qwen4's card: non-thinking profile (its generation config is the thinking one).
QWEN4_NO_THINKING='{"temperature": 0.7, "top_p": 0.8, "top_k": 20, "min_p": 0.0, "presence_penalty": 1.5}'
# Qwen3.6/3.8 templates drop the think block of every assistant turn before the
# last user message unless this is set, so a new user message (an agent's handoff
# or a typed follow-up) re-renders the whole agentic history and misses the cache:
# 55K-token handoff on qwen36, 120 s to the first token without it, 1.3 s with it
# (benchmarks/session-endurance/tool-choice-none-handoff-2026-11-28.json).
PRESERVE_THINKING='{"preserve_thinking": true}'
# Qwen3, Qwen3.5 and Gemma 4 checkpoint templates do the same with no switch:
# scripts/{qwen3,qwen35,gemma4}_chat_template.jinja are those templates with the
# same preserve_thinking condition (byte-identical without it; issue #38).
# Nemotron's own template has the switch under another name.
KEEP_HISTORY_THINKING='{"truncate_history_thinking": false}'
CHAT_TEMPLATE=""
REASONING=""
WARMUP=""
WATCHDOG=600
KV_CACHE="fp8"
EXTRA_ARGS="${EXTRA_ARGS:-}"
# Presets that set this derive --max-total-tokens from the resolved
# CTX * MAX_RUNNING (after env/CLI overrides). MAX_TOTAL_TOKENS=<n> overrides.
MAX_TOTAL_FROM_CTX=""

# --- Model presets (tuned for 64GB unified memory) ---
apply_preset() {
    case "$1" in
        devstral)
            # Mistral3ForConditionalGeneration — vision-capable.
            # --enable-multimodal exposes the image path (patches 007/009/010
            # /011/012 + VLM detection make it actually work).
            # --tool-call-parser mistral matches 3090 sister-team mapping for
            # Mistral-arch models (Devstral emits `[TOOL_CALLS]` tags); without
            # the parser SGLang serves the raw tag as assistant text and any
            # coding harness silently drops the call.
            MODEL="${MODEL:-mlx-community/Devstral-Small-2-24B-Instruct-2512-4bit}"
            CTX=32768; MAX_RUNNING=16; CHUNKED=8192
            CHAT_TEMPLATE="--chat-template \$SCRIPT_DIR/devstral_chat_template.jinja"
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --tool-call-parser mistral"
            WARMUP="--skip-server-warmup"
            ;;
        coder-30b)
            # 4bit-DWQ (Distillation Weight Quantization) is the clean variant
            # — the original 4bit upload has 10 dead layers (model.layers.36/46
            # weight + biases all-zero, attention output collapses through those
            # two layers). check_mlx_quant_scales.py catches it; DWQ is 9/9.
            # --tool-call-parser qwen3_coder matches the 3090 sister-team
            # convention on every Qwen3-Coder preset (XML <tool_call> tag
            # parsing into tool_calls[]); operates on output tokens only so
            # safe under greedy MLX decode.
            MODEL="${MODEL:-mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ}"
            # Patches 030 and 038 (on by default for this preset, =0 / =1
            # restore the stock path): fused MoE router launches and a decode
            # step submitted in five parts. Mirrored A/B against the stock
            # path: 6.5-7.2 % / 3.4-7.1 % / 2.9-3.6 % more decode at 1K / 8K / 30K,
            # +5.9 % aggregate at 8 streams, prefill and wired memory level.
            export SGLANG_MLX_FUSE_MOE_ROUTER="${SGLANG_MLX_FUSE_MOE_ROUTER:-1}"
            export SGLANG_MLX_DECODE_SUBMIT_PARTS="${SGLANG_MLX_DECODE_SUBMIT_PARTS:-5}"
            CTX=32768; MAX_RUNNING=8; CHUNKED=4096
            EXTRA_ARGS="$EXTRA_ARGS --tool-call-parser qwen3_coder"
            ;;
        coder-next)
            # Qwen3-Coder-Next is a Qwen3-Next DeltaNet hybrid (~80B). See the
            # "Coder-Next-80B infeasible on M4" memory before retrying — the
            # weights + PyTorch/mlx_vlm/torchcodec import surface exceed 64GB
            # in practice. --disable-radix-cache required like other hybrids.
            # qwen3_coder tool-call parsing matches the family convention.
            MODEL="${MODEL:-mlx-community/Qwen3-Coder-Next-4bit}"
            CTX=8192; MAX_RUNNING=1; CHUNKED=4096
            EXTRA_ARGS="$EXTRA_ARGS --disable-radix-cache --tool-call-parser qwen3_coder"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            ;;
        gemma4)
            # Gemma 4 26B-A4B MoE + vision, on the same attention path as
            # gemma4-31b (patch 042: the full-attention layers take their values
            # from the key projection; the pool holds the full-attention layers
            # only, which is what lets the radix cache run).
            # --reasoning-parser gemma4 matches both sister teams' convention:
            # without it, chat_template_kwargs={"enable_thinking": true}
            # output stays as a raw <think>...</think> block in content
            # instead of being split into reasoning_content.
            # --tool-call-parser gemma4: Gemma 4 emits `<|tool_call>` tags.
            # --enable-multimodal: patch 002 forces multimodal=False by default;
            # patch 014's Gemma4ImageOnlyProcessor stands in for the missing
            # preprocessor_config.json / video_preprocessor_config.json.
            MODEL="${MODEL:-mlx-community/gemma-4-26b-a4b-it-4bit}"
            CHAT_TEMPLATE="--chat-template \$SCRIPT_DIR/gemma4_chat_template.jinja"
            TEMPLATE_KWARGS="${TEMPLATE_KWARGS-$PRESERVE_THINKING}"
            # 32K context, radix cache on; the pool holds what the running
            # requests can (CTX * MAX_RUNNING, as on gemma4-31b); 1024-token chunks.
            CTX=32768; MAX_RUNNING=8; CHUNKED=1024
            MAX_TOTAL_FROM_CTX=1
            AUX_PATH_STATES="${AUX_PATH_STATES:-3}"
            # Google's assistant draft (patch 066), one drafted token per step:
            # a verify row costs this MoE more of its 16 ms step than it costs
            # the dense 31B, so the gain is 64 -> 71 tok/s on prose, 78 on code,
            # and two drafts lose on prose. DSPARK_DRAFT= (empty) runs without.
            # SGLANG_MLX_DSPARK_ADAPTIVE=1 SGLANG_MLX_DSPARK_DRAFTS=2 (patch 076, off by
            # default) picks 0 to 2 drafts per step from the request's acceptance:
            # ahead on long replies, 2 to 3 % behind on short greedy ones.
            if [[ "$MODEL" == "mlx-community/gemma-4-26b-a4b-it-4bit" ]]; then
                DSPARK_DRAFT="${DSPARK_DRAFT-google/gemma-4-26B-A4B-it-assistant}"
                export SGLANG_MLX_DSPARK_DRAFTS="${SGLANG_MLX_DSPARK_DRAFTS:-1}"
            fi
            # Patches 038 and 075 (on by default for this preset, =1 restores
            # the single submission): a decode step and the draft's verify
            # forward reach the GPU in five parts. Bit-identical; 80.4 against
            # 75.6 tok/s at 1K and 60.9 against 59.0 at 7.6K with the draft,
            # 67.5 against 62.1 and 62.8 against 58.4 without, cold prefill
            # equal (benchmarks/perf/2026-12-01/moe-step/).
            export SGLANG_MLX_DECODE_SUBMIT_PARTS="${SGLANG_MLX_DECODE_SUBMIT_PARTS:-5}"
            REASONING="--reasoning-parser gemma4"
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --tool-call-parser gemma4"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            ;;
        gemma4-31b)
            # mlx-community/gemma-4-31b-4bit (no `-it`) is a BASE model:
            # no chat template, no special tokens, no instruction tuning.
            # Chat completions returned garbage start tokens. Switched to
            # the instruction-tuned variant which speaks Gemma turn format.
            # --reasoning-parser gemma4 — see gemma4 preset comment for why.
            # --tool-call-parser gemma4 — see gemma4 preset comment for why.
            MODEL="${MODEL:-mlx-community/gemma-4-31b-it-mxfp4}"
            CHAT_TEMPLATE="--chat-template \$SCRIPT_DIR/gemma4_chat_template.jinja"
            TEMPLATE_KWARGS="${TEMPLATE_KWARGS-$PRESERVE_THINKING}"
            # 32K context, radix cache on. A cold read runs at ~85 tok/s
            # (17K tokens in 196 s), and a follow-up turn on the same prefix
            # returns in 5 s with the same greedy text as a cold run. The pool
            # holds the 10 full-attention layers only (4 KV heads x 512, bf16:
            # 82 KB per token); patch 042 sizes it from those layers, which is
            # what the radix cache needed on this model. 1024-token chunks: a
            # prefill chunk holds 32 heads x chunk x context attention scores.
            # MAX_TOTAL_FROM_CTX: the pool holds what the running requests can
            # (CTX * MAX_RUNNING tokens). Sized from MEM_FRAC instead it takes
            # 262K tokens (21.5 GB) and, with eight slots' windowed caches on top,
            # the OOM guard killed the server at 1.4K tokens in flight.
            CTX=32768; MAX_RUNNING=4; CHUNKED=1024
            MAX_TOTAL_FROM_CTX=1
            AUX_PATH_STATES="${AUX_PATH_STATES:-3}"
            # Google's assistant draft for this model (0.9 GB, patch 066): a
            # request decoding alone verifies two drafted tokens per step
            # (12.5 -> 21 tok/s on prose, 23 on code). DSPARK_DRAFT= (empty)
            # runs without it.
            if [[ "$MODEL" == "mlx-community/gemma-4-31b-it-mxfp4" ]]; then
                DSPARK_DRAFT="${DSPARK_DRAFT-google/gemma-4-31B-it-assistant}"
            fi
            REASONING="--reasoning-parser gemma4"
            # --enable-multimodal — see gemma4 preset comment.
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --tool-call-parser gemma4"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            ;;
        qwen35)
            HYBRID_AUX=1
            # Qwen3_5ForConditionalGeneration — DeltaNet hybrid + vision + VIDEO.
            # video_grid_thw / second_per_grid_ts already flow through tp_worker
            # mm_extra_kwargs path (see SGLang commit 2a327f0 for upstream fix).
            # Radix cache enabled — DeltaNet state is snapshotted via
            # MlxAuxiliaryStatePool (no_buffer strategy, patch 008); greedy
            # determinism validated on the same machinery as qwen36.
            MODEL="${MODEL:-mlx-community/Qwen3.5-27B-4bit}"
            CHAT_TEMPLATE="--chat-template \$SCRIPT_DIR/qwen35_chat_template.jinja"
            TEMPLATE_KWARGS="${TEMPLATE_KWARGS-$PRESERVE_THINKING}"
            # MAX_RUNNING=4: patch 034 keeps the mRoPE position delta per
            # request, and patch 035 (on by default for this preset, =0
            # restores one forward per request) decodes a step of several
            # requests as one forward: 25.6 / 35.9 tok/s aggregate at 2 / 4
            # streams against 14.4 / 14.8, single stream unchanged
            # (benchmarks/perf/2026-11-10/concurrent/VERDICT.md).
            export SGLANG_MLX_BATCH_MROPE_DECODE="${SGLANG_MLX_BATCH_MROPE_DECODE:-1}"
            # --tool-call-parser qwen3_coder per 3090 mapping: every Qwen3.5/3.6
            # family member emits `<function=NAME>...</function>` XML tool calls
            # that need the qwen3_coder parser to surface as structured tool_calls.
            CTX=32768; MAX_RUNNING=4; CHUNKED=8192
            REASONING="--reasoning-parser qwen3"
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --tool-call-parser qwen3_coder"
            WARMUP="--skip-server-warmup"
            ;;
        qwen35-9b-8bit)
            HYBRID_AUX=1
            # Smaller Qwen3.5 (9B) at higher precision (8-bit). Same DeltaNet
            # hybrid + vision architecture as qwen35; needs patch 013 for
            # correctness. Better quality/memory tradeoff than 27B-4bit for
            # most workloads (~10 GB resident vs ~14 GB). Radix cache enabled
            # (same aux-state snapshot path as qwen35).
            MODEL="${MODEL:-mlx-community/Qwen3.5-9B-MLX-8bit}"
            CHAT_TEMPLATE="--chat-template \$SCRIPT_DIR/qwen35_chat_template.jinja"
            TEMPLATE_KWARGS="${TEMPLATE_KWARGS-$PRESERVE_THINKING}"
            # Neither the checkpoint nor Qwen/Qwen3.5-9B ships a
            # generation_config.json; the 27B's values are the model card's
            # thinking-mode setting for precise coding.
            SAMPLING_FALLBACK="${SAMPLING_FALLBACK-$QWEN3_SAMPLING}"
            # Patch 035 (on by default, =0 runs one forward per request): a step
            # of several requests decodes as one forward. 1 / 2 / 4 / 8 streams:
            # 26.8 / 48.5 / 84.6 / 97.2 tok/s aggregate against 25.7 / 26.1 / 26.7 /
            # 26.5, one stream unchanged (benchmarks/perf/2026-11-29/streams/).
            # Greedy text then depends on which steps had company; =0 keeps solo text.
            export SGLANG_MLX_BATCH_MROPE_DECODE="${SGLANG_MLX_BATCH_MROPE_DECODE:-1}"
            CTX=32768; MAX_RUNNING=8; CHUNKED=8192
            REASONING="--reasoning-parser qwen3"
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --tool-call-parser qwen3_coder"
            WARMUP="--skip-server-warmup"
            ;;
        qwen3-32b)
            # 4bit-DWQ variant: scanner-clean (449/449 layers healthy),
            # MMLU 89.5% / HumanEval 95% vs 86.7% / 87.5% on standard 4bit.
            # Wins on both axes — clean swap.
            # --tool-call-parser qwen per 3090 mapping: Qwen3 base/generalist
            # (non-Coder, non-3.5/3.6) emits JSON-in-tag `<tool_call>{json}</tool_call>`
            # which the qwen parser handles.
            MODEL="${MODEL:-mlx-community/Qwen3-32B-4bit-DWQ}"
            CHAT_TEMPLATE="--chat-template \$SCRIPT_DIR/qwen3_chat_template.jinja"
            TEMPLATE_KWARGS="${TEMPLATE_KWARGS-$PRESERVE_THINKING}"
            # The checkpoint ships no generation_config.json, so a chat request
            # with no sampling fields would decode at temperature 1.0 over the
            # whole vocabulary. This build holds a third of its probability
            # beyond the top 1000 tokens there (0.34 mean, 0.62 worst position,
            # scripts/eval/check_mlx_logit_tail.py) and returns token soup;
            # greedy, temperature 0.6 and top-k 20 are coherent. The fallback
            # is the base model's generation config.
            SAMPLING_FALLBACK="${SAMPLING_FALLBACK-$QWEN3_SAMPLING}"
            CTX=32768; MAX_RUNNING=4; CHUNKED=8192
            REASONING="--reasoning-parser qwen3"
            EXTRA_ARGS="$EXTRA_ARGS --tool-call-parser qwen"
            ;;
        qwen3-moe)
            # 4bit-DWQ variant: scanner-clean, MMLU 91.2% vs 83.3% on standard 4bit
            # (+7.9 pp), HumanEval -5 pp. Net win for general-knowledge agentic work.
            # --tool-call-parser qwen — see qwen3-32b for rationale.
            #
            # Concurrent batched decode verified 2026-05-17: MAX_RUNNING=4 +
            # default chunk=4096 + mem-fraction-static=0.7 handles 16 in-flight
            # prompts cleanly. Peak observed throughput ~158 tok/s at
            # 13 concurrent decode on Qwen3-30B-A3B-4bit-DWQ. MAX_RUNNING
            # bumped 8 → 16 since SGLang's cap doesn't actually limit MLX's
            # batched decode path (patch 011); the real ceiling is set by
            # what fits in the activation budget, and 16 fits.
            MODEL="${MODEL:-mlx-community/Qwen3-30B-A3B-4bit-DWQ}"
            CHAT_TEMPLATE="--chat-template \$SCRIPT_DIR/qwen3_chat_template.jinja"
            TEMPLATE_KWARGS="${TEMPLATE_KWARGS-$PRESERVE_THINKING}"
            # No generation_config.json in the checkpoint: the base model's
            # sampling defaults stand in (see qwen3-32b).
            SAMPLING_FALLBACK="${SAMPLING_FALLBACK-$QWEN3_SAMPLING}"
            # Patches 030 and 038 (on by default for this preset, =0 / =1
            # restore the stock path): fused MoE router launches and a decode
            # step submitted in five parts. Mirrored A/B against the stock
            # path: 6.3-6.6 % / 2.6-5.7 % / 2.6-4.6 % more decode at 1K / 8K / 30K,
            # +5.2 % aggregate at 8 streams, prefill and wired memory level.
            export SGLANG_MLX_FUSE_MOE_ROUTER="${SGLANG_MLX_FUSE_MOE_ROUTER:-1}"
            export SGLANG_MLX_DECODE_SUBMIT_PARTS="${SGLANG_MLX_DECODE_SUBMIT_PARTS:-5}"
            CTX=32768; MAX_RUNNING=16; CHUNKED=4096
            REASONING="--reasoning-parser qwen3"
            EXTRA_ARGS="$EXTRA_ARGS --tool-call-parser qwen"
            ;;
        smol-docling)
            # VLM smoke test: smallest available MLX VLM (256M params).
            # Used for MLX vision investigation — patch 002 normally disables
            # multimodal but `--enable-multimodal` on the CLI overrides
            # (the patch only forces False when enable_multimodal is None).
            MODEL="${MODEL:-ds4sd/SmolDocling-256M-preview-mlx-bf16}"
            CTX=8192; MAX_RUNNING=1; CHUNKED=4096
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --disable-radix-cache"
            WARMUP="--skip-server-warmup"
            ;;
        qwen36)
            HYBRID_AUX=1
            # Qwen3.6-35B-A3B MoE+DeltaNet+VL. Sister teams (3090/R9700) use
            # this as their flagship 256K agentic model. Vision + VIDEO capable
            # (qwen_vl.preprocess_video, video_grid_thw / second_per_grid_ts).
            # Radix cache enabled: the MLX cache layout snapshots DeltaNet
            # state via MlxAuxiliaryStatePool (patch 008); greedy outputs are
            # token-identical with and without a prefix-cache hit.
            MODEL="${MODEL:-mlx-community/Qwen3.6-35B-A3B-4bit}"
            # --enable-multimodal required: patch 002 forces multimodal=False
            # when unset; without this flag the SGLang multimodal gate drops
            # incoming images before they reach the model. Probe sweep
            # 2026-05-16 showed Qwen3.6 vision FAIL with fabricated reasoning
            # content (e.g. "cartoon character with blue skin and pointy ears"
            # for a red-circle-on-white prompt). Adding --enable-multimodal
            # routes image bytes into the patch 013 pixel_values plumbing —
            # same path that's been STRONG on Qwen3.5-9B-8bit since 2026-05-13.
            # Patches 030 to 032 (on by default for this preset, =0 restores
            # the stock ops): the MoE router, the DeltaNet front and the
            # decode projections of a one-token step run as fused launches.
            # 030 and 031 round once from float32 (teacher-forced KL 0.0211
            # to a float32 yardstick against 0.0165 stock), 032 is
            # bit-identical.
            export SGLANG_MLX_FUSE_MOE_ROUTER="${SGLANG_MLX_FUSE_MOE_ROUTER:-1}"
            export SGLANG_MLX_FUSE_GDN_FRONT="${SGLANG_MLX_FUSE_GDN_FRONT:-1}"
            export SGLANG_MLX_FUSE_DECODE_LINEARS="${SGLANG_MLX_FUSE_DECODE_LINEARS:-1}"
            # Patch 038 (on by default for this preset, =1 restores the single
            # submission): a decode step reaches the GPU in five parts.
            # Together with the fusions: 97.6 / 91.6 / 76.4 tok/s at 1K / 8K /
            # 30K against 85.2 / 80.5 / 69.0, +8.8 % at 65K, +6.3 % at 130K,
            # prefill and wired memory unchanged
            # (benchmarks/perf/2026-11-10/flint/VERDICT.md).
            export SGLANG_MLX_DECODE_SUBMIT_PARTS="${SGLANG_MLX_DECODE_SUBMIT_PARTS:-5}"
            # Patch 096 (on by default for this preset, =0 restores 030's block): a
            # one-row step's experts run in patch 090's two kernels after the router,
            # bit-identical. Without the MTP head 2.2 to 3.5 % faster to 30K, mix +3.3 %;
            # with it within noise (benchmarks/perf/2026-12-20/qwen36-moe-kernels/).
            export SGLANG_MLX_QWEN36_MOE_KERNELS="${SGLANG_MLX_QWEN36_MOE_KERNELS:-1}"
            # Patch 035 (on by default, =0 runs one forward per request): a step
            # of several requests decodes as one forward. 1 / 2 / 4 / 8 streams:
            # 94.6 / 124.5 / 163.9 / 187.7 tok/s aggregate against 93.3 / 92.1 /
            # 97.7 / 95.6, one stream unchanged
            # (benchmarks/perf/2026-11-29/streams/). A greedy request's text then
            # depends on which of its steps had company (one row and several
            # rows round differently); =0 keeps solo text under load. The 256K
            # recipe pins MAX_RUNNING=1.
            export SGLANG_MLX_BATCH_MROPE_DECODE="${SGLANG_MLX_BATCH_MROPE_DECODE:-1}"
            # The checkpoint's MTP head drafts for a request decoding alone
            # (scripts/extract_qwen_mtp.sh Qwen/Qwen3.6-35B-A3B writes it once), with
            # lazy drafts (093), undrafted steps chained (092) and Qwen3.6's adaptive
            # draft count (095): six-prompt mix 99.5 -> 117.8 tok/s, decode_ab +23 to
            # 34 % to 8K and +13 % at 30K, omp turns +3 to 4 %. A context over 64K
            # (the long-context recipes) runs without it; DSPARK_DRAFT= (empty) too.
            MTP_HEAD="${MTP_DRAFTS:-$HOME/AI/models/mtp-drafts}/Qwen3.6-35B-A3B-mtp"
            if [[ "$MODEL" == mlx-community/Qwen3.6-35B-A3B-4bit && -f "$MTP_HEAD/config.json" \
                  && "${ENV_CTX:-0}" -le 65600 ]]; then
                DSPARK_DRAFT="${DSPARK_DRAFT-$MTP_HEAD}"
                export SGLANG_MLX_DSPARK_DRAFTS="${SGLANG_MLX_DSPARK_DRAFTS:-2}"
                export SGLANG_MLX_DSPARK_ADAPTIVE="${SGLANG_MLX_DSPARK_ADAPTIVE:-1}"
                export SGLANG_MLX_LOOKUP_CHAIN="${SGLANG_MLX_LOOKUP_CHAIN:-1}"
                export SGLANG_MLX_LAZY_DRAFTS="${SGLANG_MLX_LAZY_DRAFTS:-1}"
                # Change 101: drafts are picked among token ids below 65,536, the added tokens and
                # the ids the request has used. Replayed omp turns +3.7 %, the prompt mix's greedy
                # code +5.7 % (benchmarks/perf/2026-12-21/qwen36-draft-pick/). 0 picks over every row.
                export SGLANG_MLX_MTP_PICK_ROWS="${SGLANG_MLX_MTP_PICK_ROWS:-65536}"
            fi
            CTX=32768; MAX_RUNNING=8; CHUNKED=4096
            REASONING="--reasoning-parser qwen3"
            TEMPLATE_KWARGS="${TEMPLATE_KWARGS-$PRESERVE_THINKING}"
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --tool-call-parser qwen3_coder"
            WARMUP="--skip-server-warmup"
            ;;
        qwen36-27b)
            HYBRID_AUX=1
            # Qwen3.6-27B (Dense, no MoE). Pure DeltaNet+VL variant of the
            # Qwen3.6 family — smaller weights than 35B-A3B, no MoE indirection
            # so decode is dense-bound. Same hybrid-cache + VLM-wrapper path
            # as qwen35 / qwen36 (patches 013/015 load-bearing).
            # Radix cache enabled (same aux-state snapshot path as qwen36).
            # --enable-multimodal required for vision — see qwen36 preset
            # comment. probe_vision FAIL on 2026-05-16 without it.
            MODEL="${MODEL:-mlx-community/Qwen3.6-27B-4bit}"
            # 2048-token chunks: an 8192-token chunk into a 26K-token prefill on a
            # 27B DeltaNet build panicked the GPU driver (IOGPUMemory
            # "completeMemory() prepare count underflow", macOS 26.2).
            # Patch 035 (on by default, =0 runs one forward per request): a step
            # of several requests decodes as one forward. Qwen3.6-27B, 1 / 2 / 4 /
            # 8 streams: 15.1 / 27.7 / 39.8 / 37.9 tok/s aggregate against 14.9 /
            # 15.6 / 16.0 / 15.0; Qwen3.8-27B 15.2 / 28.0 / 40.5 / 40.4, Qwopus
            # 15.1 / 27.6 / 39.5 / 40.9 (benchmarks/perf/2026-11-29/streams/).
            # Past four streams the aggregate stops and each stream halves, so
            # four slots. Greedy text then depends on which steps had company
            # (one row and several round differently); =0 keeps solo text.
            export SGLANG_MLX_BATCH_MROPE_DECODE="${SGLANG_MLX_BATCH_MROPE_DECODE:-1}"
            # Qwen3.8-27B has a published DSpark draft (RedHatAI, Apache-2.0;
            # patches 061, 062, 065): a request decoding alone verifies two
            # drafted tokens per step (14 -> 21 tok/s on prose, 14 -> 28 on
            # code, greedy and sampled). The Qwopus fine-tune keeps nearly the
            # same acceptance (20 / 27). DSPARK_DRAFT= (empty) runs without it.
            # Qwen3.6-27B drafts with the MTP head of its original checkpoint
            # (patch 067; scripts/extract_qwen_mtp.sh Qwen/Qwen3.6-27B writes
            # it once): 14 -> 25 tok/s on prose, 27 on code. Without the
            # extracted head the preset decodes plain.
            MTP_HEAD="${MTP_DRAFTS:-$HOME/AI/models/mtp-drafts}/Qwen3.6-27B-mtp"
            case "$MODEL" in
                mlx-community/Qwen3.8-27B-4bit|mattbucci/Qwopus3.8-27B-Coder-Flash-MLX-4bit)
                    DSPARK_DRAFT="${DSPARK_DRAFT-RedHatAI/Qwen3.8-27B-speculator.dspark}";;
                mlx-community/Qwen3.6-27B-4bit)
                    [[ -f "$MTP_HEAD/config.json" ]] && DSPARK_DRAFT="${DSPARK_DRAFT-$MTP_HEAD}";;
            esac
            CTX=32768; MAX_RUNNING=4; CHUNKED=2048
            REASONING="--reasoning-parser qwen3"
            TEMPLATE_KWARGS="${TEMPLATE_KWARGS-$PRESERVE_THINKING}"
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --tool-call-parser qwen3_coder"
            WARMUP="--skip-server-warmup"
            ;;
        nemotron-omni)
            # NVIDIA Nemotron-3-Nano-Omni-30B-A3B-Reasoning (NemotronH_Nano_Omni_Reasoning_V3).
            # Vision-capable + reasoning-mode variant of nemotron-30b — potentially
            # replaces it if load + probes pass. Same memory footprint (19.6 GB,
            # 4 safetensors), conversion via mlx-vlm 0.4.5. Has both
            # processor_config.json + preprocessor_config.json so AutoProcessor
            # construction works without the gemma4-style bypass patch.
            #
            # Risk: NemotronH_Nano_Omni_Reasoning_V3 is a newer architecture class
            # than what patch 009 wrapped (Mamba2+Attn+MoE without vision tower).
            # May need additional wrapping for the vision side.
            MODEL="${MODEL:-mlx-community/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-4bit}"
            CTX=32768; MAX_RUNNING=1; CHUNKED=4096
            REASONING="--reasoning-parser nemotron_3"
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --disable-radix-cache"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            ;;
        nemotron-30b)
            HYBRID_AUX=1
            # NVIDIA Nemotron-3-Nano-30B-A3B (NemotronH hybrid: Mamba2 +
            # Attention + MoE). 30B total, 3B active (128 experts top-6,
            # 1 shared), 52 layers, 262K native context. No RoPE — position
            # info comes from interleaved Mamba layers.
            #
            # Block pattern "MEMEM*EMEMEM*..." → ArraysCache for M (Mamba)
            # layers, KVCache for * (attention), nothing for E (MoE) / -
            # (MLP). _detect_hybrid catches it via ArraysCache; patch 013
            # routes make_cache() through language_model.
            # Eight slots: a decode step of several requests runs as one forward
            # (patch 060; attention without rotation, Mamba2 blocks on merged
            # state). Aggregate 92 / 129 / 153 / 161 tok/s at 1 / 2 / 4 / 8
            # streams, against 92 / 105 / 114 / 92 one forward per request. The
            # pool holds what the running requests can (CTX * MAX_RUNNING).
            MODEL="${MODEL:-mlx-community/NVIDIA-Nemotron-3-Nano-30B-A3B-4bit}"
            TEMPLATE_KWARGS="${TEMPLATE_KWARGS-$KEEP_HISTORY_THINKING}"
            export SGLANG_MLX_BATCH_NOPE_DECODE="${SGLANG_MLX_BATCH_NOPE_DECODE:-1}"
            CTX=32768; MAX_RUNNING=8; CHUNKED=4096
            MAX_TOTAL_FROM_CTX=1
            # Radix cache enabled: Mamba2 state rides the same
            # MlxAuxiliaryStatePool snapshot path as DeltaNet.
            # --reasoning-parser nemotron_3 — Nemotron-3-Nano emits verbose
            # thinking traces; without the parser they consume the 1024-tok
            # MC eval budget before the model answers. Initial M4 quality
            # eval landed at MMLU 77 / HE 10 / LAB-Bench 19.4 specifically
            # because of this (README quality table footnote ¶). Wiring
            # nemotron_3 should bump HE + LAB-Bench substantially.
            # --tool-call-parser qwen3_coder — the model emits qwen3-coder
            # format tool markup (<tool_call><function=...><parameter=...>;
            # check_tool_call transcript in
            # benchmarks/quality/tool-call-gate-matrix-20260719.md).
            EXTRA_ARGS="$EXTRA_ARGS --tool-call-parser qwen3_coder"
            REASONING="--reasoning-parser nemotron_3"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            ;;
        inkling2)
            # Inkling-2-Mini (26.4B total / 3.4B active looped MoE: 24 layers, the
            # 6..17 core runs 3 passes = 48 layer visits; 128 experts top-8; 1024-token
            # local + 4 global layers; short convolutions; vision tower in the
            # checkpoint). mlx-community's 4-bit build keeps the vendor's NVFP4 /
            # MXFP8 experts. It needs mlx-lm PR 2086 (new models layout), so it runs
            # from its own conda env (scripts/setup_inkling_env.sh). Patch 045: the
            # runner keeps the model's own 48-entry cache list per request (native
            # cache mode), a prefix cache of several conversations for follow-up turns
            # (patches 048, 063) instead of the radix cache. Patch 085: images (one token
            # per 40 x 40 pixel block; an image over SGLANG_INKLING2_IMAGE_MAX_TOKENS
            # blocks, default 1024, is scaled down). enable_thinking does not
            # switch its thinking; reasoning_effort does ("none" to "max", default 0.9).
            # SGLANG_MLX_INKLING_LOOPCD=1 (patch 053, off by default) decodes with
            # LoopCD: the last loop pass contrasted with the first, outside thinking
            # blocks; thinking tokens cost the same, guided ones about 14 % more.
            # SGLANG_MLX_INKLING_LOOPCD_MODE=hidden (patch 074) contrasts the loop's
            # state ahead of the coda instead: no reference visits, answers at the stock rate.
            # DSpark draft (patches 046-047): intuit/Inkling-2-Mini-dspark, three drafts
            # per verify forward (each extra verify row reads more experts on this
            # MoE); greedy decode 30.6 -> 42.3 tok/s at 1K, 16.9 -> 20.8 at 131K
            # (benchmarks/dspark/). DSPARK_DRAFT= (empty) runs without it; a local
            # directory with mtp.safetensors + config.json also works.
            DSPARK_DRAFT="${DSPARK_DRAFT-intuit/Inkling-2-Mini-dspark}"
            export SGLANG_MLX_DSPARK_DRAFTS="${SGLANG_MLX_DSPARK_DRAFTS:-3}"
            CONDA_ENV="${INKLING_CONDA_ENV:-sglang-101-inkling}"
            MODEL="${MODEL:-mlx-community/Inkling-2-Mini-4bit}"
            # Four slots: requests decoding in the same step share one forward
            # (patches 056-058). One stream 54 tok/s, four 78 tok/s
            # aggregate; a request alone drafts with DSpark, shared steps do not.
            # Prefill is one request at a time. SGLANG_MLX_INKLING_BATCH=0 with
            # MAX_RUNNING=1 is the one-at-a-time server.
            export SGLANG_MLX_INKLING_BATCH="${SGLANG_MLX_INKLING_BATCH:-1}"
            # Patches 038 and 075 (on by default, =1 restores the single
            # submission): a decode step and the DSpark verify forward reach the
            # GPU in five parts. Bit-identical; 46.2 against 41.2 tok/s at 1K and
            # 29.3 against 26.7 at 7.7K (benchmarks/perf/2026-12-01/moe-step/).
            export SGLANG_MLX_DECODE_SUBMIT_PARTS="${SGLANG_MLX_DECODE_SUBMIT_PARTS:-5}"
            CTX=32768; MAX_RUNNING=4; CHUNKED=2048
            REASONING="--reasoning-parser inkling"
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --tool-call-parser inkling2 --disable-radix-cache"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            ;;
        qwen4)
            # Qwen4-35B-A3B (35B total / 3B active MoE: 256 experts top-8 plus a
            # shared one; 40 layers, 30 Gated DeltaNet and 10 Qwen Sparse Attention,
            # whose indexer picks 2048 keys per query from 4-token block keys; four
            # hyper-connection streams; a 20B n-gram embedding at layer 2; vision
            # tower). mlx-lm PR 2141 runs it, so it uses its own conda env
            # (scripts/setup_qwen4_env.sh). Patch 077: the runner keeps the model's
            # own cache list per request (native cache mode, as inkling2) with the
            # native prefix cache for follow-up turns. Patch 080: images (the vision
            # tower runs on SGLang's patch rows; the prefix cache keys each image by its
            # pixels). reasoning_effort ("off", "low", "high", "xhigh") sets thinking;
            # enable_thinking=false is "off".
            CONDA_ENV="${QWEN4_CONDA_ENV:-sglang-101-qwen4}"
            MODEL="${MODEL:-mlx-community/Qwen4-35B-A3B-4bit}"
            # Patches 038 and 077 (=1 restores the single submission): a decode step
            # reaches the GPU in five parts. Bit-identical; 60.0 against 52.9 tok/s
            # at 1K and 54.4 against 47.8 at 7.6K (benchmarks/perf/2026-12-04/qwen4/).
            export SGLANG_MLX_DECODE_SUBMIT_PARTS="${SGLANG_MLX_DECODE_SUBMIT_PARTS:-5}"
            # Patch 081: the release's MTP head drafts (scripts/fetch_qwen4_mtp.py writes it
            # once, 1.7 GB, pinned to the release's second head, e45bb952); 0 to 3 drafts per
            # step, chosen per request from its acceptance. On replayed omp turns the second
            # head makes 2.80 tokens a forward against the first's 2.03, 13 to 17 % faster
            # decode (benchmarks/perf/2026-12-17/qwen4-mtp-heads/).
            # Without the head, or with DSPARK_DRAFT= (empty), the preset decodes plain.
            # Patch 082: QWEN4_LOOP=<loop adapter dir> (sliderforthewin/Looped-Qwen4-35B-A3B's
            # mlx/default_t2 or default_t3) runs layers 12..27 two or three passes per token;
            # it turns the MTP head off (the head reads unlooped streams).
            if [[ -n "${QWEN4_LOOP:-}" ]]; then
                export SGLANG_MLX_QWEN4_LOOP="$QWEN4_LOOP"
                DSPARK_DRAFT="${DSPARK_DRAFT-}"
            fi
            # Patch 086 (=0 on the three flags restores mlx-lm's own step): a Qwen4 decode step is about 6,000
            # primitives and is bound by MLX encoding them on the host, not by the GPU.
            # Three kernels for the hyper-connection arithmetic, the fused MoE router and
            # one matmul per set of same-input linears cut it to about 4,000, and a 200 MB
            # command buffer (MLX's is 40) removes most of the commits: 16.9 to 13.7 ms a
            # step raw, 58.6 to 69.1 tok/s served without the draft, 73.7 to 79.4 on the
            # prompt mix with it. The kernels move the distribution as far as a change of
            # prefill chunk size does (KL 0.011 against 0.010).
            if [[ -z "${QWEN4_LOOP:-}" ]]; then
                export SGLANG_MLX_FUSE_QWEN4_STEP="${SGLANG_MLX_FUSE_QWEN4_STEP:-1}"
                export SGLANG_MLX_FUSE_MOE_ROUTER="${SGLANG_MLX_FUSE_MOE_ROUTER:-1}"
                export SGLANG_MLX_FUSE_DECODE_LINEARS="${SGLANG_MLX_FUSE_DECODE_LINEARS:-1}"
                # Patch 088: a decode row's hyper-connection reads (norm, both projections, the mix)
                # in two kernels each, from Rapid-MLX: 3,951 to 3,071 primitives a step, 0.9 ms
                # a token served without the draft (+6 to 7 % at 0.5K to 30K); teacher-forced KL
                # 0.0066 against patch 086's path. Verify forwards keep 086's (slower there).
                export SGLANG_MLX_QWEN4_HC_KERNELS="${SGLANG_MLX_QWEN4_HC_KERNELS:-1}"
                # Patch 089: a decode row's GatedDeltaNet in one kernel between its projections,
                # from Rapid-MLX; bit-identical to mlx-lm's forward, 3,071 to 2,321 primitives a
                # step, 0.4 ms a token served without the draft (+3 %).
                export SGLANG_MLX_QWEN4_GDN_KERNEL="${SGLANG_MLX_QWEN4_GDN_KERNEL:-1}"
                # Patch 090: a decode row's MoE block in two kernels after the router, from
                # Rapid-MLX, with the router weight cast to float32 once; bit-identical to patch
                # 030's block, 2,321 to 1,561 primitives a step, 0.4 ms a token served without
                # the draft (+2.6 to 3.5 %).
                export SGLANG_MLX_QWEN4_MOE_KERNELS="${SGLANG_MLX_QWEN4_MOE_KERNELS:-1}"
                # Patch 097: the router's float32 logits from its bf16 weight in one kernel with
                # MLX's one-row matrix-vector layout, where 090 reads a float32 copy (2 MB a block
                # against 1 MB); bit-identical, raw step 0.3 ms faster at 24 tokens and 8K
                # (benchmarks/perf/2026-12-20/qwen4-router-kernel/).
                export SGLANG_MLX_QWEN4_ROUTER_KERNEL="${SGLANG_MLX_QWEN4_ROUTER_KERNEL:-1}"
                # Patch 091: a decode row's sparse attention past the indexer's budget in four
                # kernels (scores, top-k, in-place two-pass SDPA); bit-identical to mlx-lm, served
                # without the draft 0.4 to 0.8 ms a token faster from 4K to 30K (+3 to 6 %).
                export SGLANG_MLX_QWEN4_QSA_KERNELS="${SGLANG_MLX_QWEN4_QSA_KERNELS:-1}"
                # Change 100: past 32K a verify forward's rows select through those kernels, where
                # mlx-lm scores and sorts every row's blocks together; bit-identical, decode_ab greedy
                # +0.8 % at 61K and +2 % at 122K (benchmarks/perf/2026-12-21/qwen4-head-history/).
                export SGLANG_MLX_QWEN4_QSA_VERIFY_ROWS="${SGLANG_MLX_QWEN4_QSA_VERIFY_ROWS:-1}"
                # Patch 092: with the MTP head, a step the adaptive policy drafts nothing on runs
                # chained on the ordinary path and feeds the head (+1.6 % on the six-prompt mix,
                # +2.5 % prose; omp turns unchanged). Inert without a drafter.
                export SGLANG_MLX_LOOKUP_CHAIN="${SGLANG_MLX_LOOKUP_CHAIN:-1}"
                # Patch 093: the MTP head's drafts stay on the GPU, which runs them while the host
                # builds the verify forward (same text; +4 to 6 % decode_ab, +4 % omp turns, +6 %
                # on the six-prompt mix). Inert without a drafter.
                export SGLANG_MLX_LAZY_DRAFTS="${SGLANG_MLX_LAZY_DRAFTS:-1}"
                # Patch 094: a verify forward's rows take the GatedDeltaNet kernel (wrong drafts cut by
                # running it again over the kept rows) and the hyper-connection kernels up to four rows
                # (+4 % on the six-prompt mix, +3.5 / +6 % omp turns thinking off / on). Inert without a drafter.
                export SGLANG_MLX_QWEN4_VERIFY_KERNELS="${SGLANG_MLX_QWEN4_VERIFY_KERNELS:-1}"
                # MLX_MAX_MB_PER_BUFFER= (empty) keeps MLX's own limit.
                export MLX_MAX_MB_PER_BUFFER="${MLX_MAX_MB_PER_BUFFER-200}"
                [[ -n "$MLX_MAX_MB_PER_BUFFER" ]] || unset MLX_MAX_MB_PER_BUFFER
            fi
            MTP_HEAD="${MTP_DRAFTS:-$HOME/AI/models/mtp-drafts}/Qwen4-35B-A3B-mtp"
            if [[ -z "${QWEN4_LOOP:-}" && "$MODEL" == mlx-community/Qwen4-35B-A3B-4bit && -f "$MTP_HEAD/config.json" ]]; then
                DSPARK_DRAFT="${DSPARK_DRAFT-$MTP_HEAD}"
                export SGLANG_MLX_DSPARK_DRAFTS="${SGLANG_MLX_DSPARK_DRAFTS:-3}"
                export SGLANG_MLX_DSPARK_ADAPTIVE="${SGLANG_MLX_DSPARK_ADAPTIVE:-1}"
                # Change 099: the head's layer attends over its own history, so it keeps the newest
                # 4,096 rows and not the whole prompt: a draft step holds 0.96 ms at 122K against
                # 1.97, with the same drafts kept. decode_ab +12 % at 61K, +15 % greedy and +18 %
                # sampled at 122K (benchmarks/perf/2026-12-21/qwen4-head-history/). 0 keeps everything.
                export SGLANG_MLX_MTP_HISTORY_ROWS="${SGLANG_MLX_MTP_HISTORY_ROWS:-4096}"
                # Change 101: a draft is picked among token ids below 65,536, the added tokens
                # and the ids the request has used, not all 248,320 LM-head rows (0.52 ms against
                # 1.41, the same drafts kept). Replayed omp turns +5 % with thinking on, +7 % off;
                # the prompt mix's code +5 % (32,768 loses 3 % there: short prompts write ids above
                # it). benchmarks/perf/2026-12-21/qwen4-draft-pick/. 0 picks over every row.
                export SGLANG_MLX_MTP_PICK_ROWS="${SGLANG_MLX_MTP_PICK_ROWS:-65536}"
            fi
            # Patch 084: SAMPLING_NO_THINKING="$QWEN4_NO_THINKING" gives a thinking-off request
            # that sends no sampling field the card's non-thinking profile. Off by default: on
            # the omp lane it repeats tool calls more, not less (the presence penalty counts one
            # reply's tokens, the loops run across turns; evals/swebench/runs/qwen4-nothink-*).
            CTX=32768; MAX_RUNNING=1; CHUNKED=2048
            # Four slots at the preset's context: requests decoding in the same step share one
            # forward on merged native caches (patch 058's path; mlx-lm's Qwen4 reads each row's
            # own positions and block keys). 1 / 2 / 4 streams: 90 / 109 / 149 tok/s in total
            # against 91 / 87 / 89 with a forward a request; a request alone decodes and drafts
            # as before (benchmarks/perf/2026-12-22/qwen4-batch/). Prefill is one request at a
            # time. A longer context (the 256K recipe) and the loop adapter keep one slot.
            if [[ -z "${QWEN4_LOOP:-}" && "${ENV_CTX:-0}" -le 65600 ]]; then
                MAX_RUNNING=4
                export SGLANG_MLX_INKLING_BATCH="${SGLANG_MLX_INKLING_BATCH:-1}"
            fi
            # <think>, </think>, <tool_call> and </tool_call> are special tokens in
            # this tokenizer; patch 078 keeps them in the decoded text for the parsers.
            REASONING="--reasoning-parser qwen3"
            EXTRA_ARGS="$EXTRA_ARGS --enable-multimodal --tool-call-parser qwen3_coder --disable-radix-cache"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            ;;
        flint)
            HYBRID_AUX=1
            # Recursive Flint (FlintForCausalLM): 39.8B-total / ~2.5B-active
            # MoE for coding agents — 35 sliding-window (513-token) + 14
            # full-attention layers with learned attention sinks; the full
            # layers carry no RoPE. mlx-lm's `flint` model (git pin in
            # setup.sh) runs it; patch 019 adds the mlx-vlm checkpoint-layout
            # adapter (oMLX's oQ*e quantizations store every tensor under
            # `language_model.`), the per-layer window map, NoPE + sink
            # handling in batched decode, FlintConfig registration and the
            # `flint` reasoning / tool-call parsers.
            # oQ8e (42.3 GB resident, 8.5 bpw, the highest-fidelity oMLX
            # variant) is the default. 42.3 GB of weights sit under the
            # 51.8 GB Metal working set, and the envelope is set by prefill
            # transients, not weights: with CHUNKED=1024 and a 2 GB MLX
            # buffer cache a 27K-token prefill leaves the kernel reporting
            # 17 GB available (vs 15 GB at 2048/4 GB, which is also slower
            # at depth: 585 vs 634 tok/s prefill). oQ6e (32.9 GB) and oQ4e
            # (23.5 GB) pass the same gates: MODEL=mlx-community/flint-oQ6e.
            # Radix cache ON: patch 021 keeps the 35 windowed caches in
            # auxiliary-state snapshots at the prefix boundaries the tree
            # names and restores them on an exact hit, so an agent turn
            # re-prefills only its new tokens (the 14 full layers gather from
            # the shared pool). The scheduler runs the hybrid no_buffer
            # bookkeeping for it; patch 028 keeps the overlap schedule on.
            # --max-total-tokens from CTX*MAX_RUNNING sizes the shared pool:
            # 28 KB/token on the 14 full layers, 3.7 GB at the default
            # 131072 slots, on top of the per-request contiguous copies of
            # the same layers (0.9 GB per 32K request). Set
            # MAX_TOTAL_TOKENS=131072 explicitly for CTX=131072 single-user
            # runs (CTX*4 would be a 14.7 GB pool); with the radix cache off
            # (EXTRA_ARGS="--disable-radix-cache") no pool is allocated and
            # the flag is only the scheduler's token budget.
            # --sampling-defaults model: Flint ships temperature 1.0 / top-p
            # 0.95 / top-k 20 and Recursive does not validate greedy decoding
            # (requests that set temperature=0 stay greedy).
            # Patch 037 (on by default for this preset, =0 restores the stock
            # block): the MoE router logits and the expert combine of a
            # decode step run as one launch each, bit-identical to the stock
            # ops: 91.0 tok/s greedy at 1K against 80.8 on
            # RecursiveSI/flint-int4
            # (benchmarks/perf/2026-11-10/flint/VERDICT.md).
            export SGLANG_MLX_FUSE_FLINT_MOE="${SGLANG_MLX_FUSE_FLINT_MOE:-1}"
            # Change 098 (on by default for this preset, =0 restores 037's
            # block): a one-row step's routed and shared experts run in two
            # kernels, 4-bit and 8-bit, bit-identical: oQ8e 6 to 7.7 % faster
            # from 0.5K to 30K, flint-int4 5.5 to 7.5 % to 8K
            # (benchmarks/perf/2026-12-20/flint-expert-kernels/).
            export SGLANG_MLX_FLINT_EXPERT_KERNELS="${SGLANG_MLX_FLINT_EXPERT_KERNELS:-1}"
            # Patch 038 (on by default for this preset, =1 restores the single
            # submission): a decode step reaches the GPU in five parts, so the
            # GPU runs the front of a step while the host builds the rest.
            # Bit-identical; 99.9 tok/s greedy at 1K against 93.0 on
            # RecursiveSI/flint-int4, prefill and wired memory unchanged
            # (benchmarks/perf/2026-11-10/flint/VERDICT.md).
            export SGLANG_MLX_DECODE_SUBMIT_PARTS="${SGLANG_MLX_DECODE_SUBMIT_PARTS:-5}"
            # Patch 073 (on by default for this preset, =0 keeps MLX's block
            # count): the 13 full-attention layers have 8 query heads per KV
            # head of width 128, and from 32K keys a one-row visit is faster
            # on 192 blocks than on MLX's 512 to 1,024. Raw oQ8e decode 43.8
            # to 45.1 tok/s at 49K and 33.8 to 34.7 at 98K
            # (benchmarks/perf/2026-11-30/flint-deep-attention/).
            export SGLANG_MLX_SDPA_BLOCK_LADDER="${SGLANG_MLX_SDPA_BLOCK_LADDER:-1}"
            MODEL="${MODEL:-mlx-community/flint-oQ8e}"
            CTX=32768; MAX_RUNNING=4; CHUNKED=1024
            SGLANG_MLX_CACHE_LIMIT_GB="${SGLANG_MLX_CACHE_LIMIT_GB:-2}"
            MAX_TOTAL_FROM_CTX=1
            REASONING="--reasoning-parser flint"
            EXTRA_ARGS="$EXTRA_ARGS --tool-call-parser flint --sampling-defaults model"
            WARMUP="--skip-server-warmup"; WATCHDOG=1800
            ;;
        *)
            echo "Unknown model: $1"
            echo "Run with -h for available models."
            exit 1
            ;;
    esac
}

# --- Parse arguments (save CLI overrides to apply after preset) ---
PRESET=""
CLI_CTX="" CLI_PORT="" CLI_MAX_RUNNING="" CLI_CHUNKED="" CLI_WATCHDOG="" CLI_KV_CACHE=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        -h|--help)
            head -23 "$0" | tail -22
            exit 0
            ;;
        --context-length) CLI_CTX="$2"; shift 2 ;;
        --port) CLI_PORT="$2"; shift 2 ;;
        --max-running) CLI_MAX_RUNNING="$2"; shift 2 ;;
        --chunked-prefill) CLI_CHUNKED="$2"; shift 2 ;;
        --watchdog) CLI_WATCHDOG="$2"; shift 2 ;;
        --kv-cache) CLI_KV_CACHE="$2"; shift 2 ;;
        -*)
            echo "Unknown option: $1"; exit 1 ;;
        *)
            if [[ -z "$PRESET" ]]; then
                PRESET="$1"; shift
            else
                echo "Unexpected argument: $1"; exit 1
            fi
            ;;
    esac
done

if [[ -z "$PRESET" ]]; then
    echo "Usage: $0 <model> [options]"
    echo "Run with -h for available models."
    exit 1
fi

# Env-var overrides take precedence over the preset (so callers can do
# `CTX=80000 MAX_RUNNING=4 ./scripts/launch.sh coder-30b` without editing
# the preset). CLI flags still beat env vars below. The ENV_* values
# were captured at script entry, BEFORE the script-level defaults were
# materialised into the shell — see the top-of-file note for why.
apply_preset "$PRESET"
# REASONING_OFF=1 strips --reasoning-parser, useful for agent harnesses
# (opencode) that don't surface reasoning_content into the agent loop.
[[ "${REASONING_OFF:-}" = "1" ]] && REASONING=""
[[ -n "$ENV_CTX" ]] && CTX="$ENV_CTX"
[[ -n "$ENV_MAX_RUNNING" ]] && MAX_RUNNING="$ENV_MAX_RUNNING"
[[ -n "$ENV_CHUNKED" ]] && CHUNKED="$ENV_CHUNKED"
[[ -n "$CLI_CTX" ]] && CTX="$CLI_CTX"
[[ -n "$CLI_PORT" ]] && PORT="$CLI_PORT"
[[ -n "$CLI_MAX_RUNNING" ]] && MAX_RUNNING="$CLI_MAX_RUNNING"
[[ -n "$CLI_CHUNKED" ]] && CHUNKED="$CLI_CHUNKED"
[[ -n "$CLI_WATCHDOG" ]] && WATCHDOG="$CLI_WATCHDOG"
[[ -n "$CLI_KV_CACHE" ]] && KV_CACHE="$CLI_KV_CACHE"
if [[ -n "${MAX_TOTAL_TOKENS:-}" ]]; then
    EXTRA_ARGS="$EXTRA_ARGS --max-total-tokens $MAX_TOTAL_TOKENS"
elif [[ -n "$MAX_TOTAL_FROM_CTX" ]]; then
    EXTRA_ARGS="$EXTRA_ARGS --max-total-tokens $((CTX * MAX_RUNNING))"
fi

# Resolve chat template (deferred $MODEL / $SCRIPT_DIR expansion)
CHAT_TEMPLATE=$(eval echo "$CHAT_TEMPLATE")

# --- Setup environment ---
activate_venv
setup_mlx_env

# DSpark draft: resolve a repo id to its cached snapshot (fetched once).
if [[ -n "${DSPARK_DRAFT:-}" && -z "${SGLANG_MLX_DSPARK_DRAFT:-}" ]]; then
    if [[ -d "$DSPARK_DRAFT" ]]; then
        SGLANG_MLX_DSPARK_DRAFT="$DSPARK_DRAFT"
    else
        SGLANG_MLX_DSPARK_DRAFT=$(python3 -c 'import sys; from huggingface_hub import snapshot_download; print(snapshot_download(sys.argv[1], allow_patterns=["mtp.safetensors", "model.safetensors", "config.json"]))' "$DSPARK_DRAFT")
    fi
    export SGLANG_MLX_DSPARK_DRAFT
fi

# Check memory pressure before launching large models
MEM_GB=$(get_memory_gb)
echo "=============================================="
echo "$PRESET — SGLang MLX on M4 Pro"
echo "Python  $(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
echo "MLX     $(python3 -c 'import mlx.core as mx; print(mx.__version__)')"
echo "SGLang  $(python3 -c 'import sglang; print(sglang.__version__)')"
echo "Model:  $MODEL"
echo "Context: $CTX  Port: $PORT  Memory: ${MEM_GB}GB"
echo "=============================================="

# --- Memory fraction ---
# Radix cache pre-allocates the full KV pool at startup. On Apple Silicon
# UNIFIED memory, `--mem-fraction-static` caps the fraction of the WHOLE
# pool MLX takes — there is no separate VRAM. 0.7 → ~45 GB to MLX,
# ~19 GB for kernel + Metal compile buffers + page cache + activation
# scratch + everything else. Pushing this to 0.85 was tested 2026-05-14
# and crashed the box (compressor + swap effective usage hit ~150 GB
# before macOS jetsam reaped). DO NOT raise without per-preset
# validation. Override with MEM_FRAC env var or --max-total-tokens for
# exact control.
MEM_FRAC="${MEM_FRAC:-0.7}"

# --- Build command ---
# Serve the model under a clean preset name (e.g. `coder-30b`) instead of
# the full HuggingFace path. Clients (opencode, etc.) can refer to the
# model as `sglang/coder-30b` rather than
# `sglang/mlx-community/Qwen3-Coder-30B-A3B-Instruct-4bit-DWQ`. Override
# via `SERVED_NAME=<custom>` if a specific name is needed.
SERVED_NAME="${SERVED_NAME:-$PRESET}"

CMD=(python3 -m sglang.launch_server
    --model-path "$MODEL"
    --served-model-name "$SERVED_NAME"
    --context-length "$CTX"
    --max-running-requests "$MAX_RUNNING"
    --chunked-prefill-size "$CHUNKED"
    --mem-fraction-static "$MEM_FRAC"
    --trust-remote-code
    --watchdog-timeout "$WATCHDOG"
    --port "$PORT"
    --host 0.0.0.0
    --enable-metrics
    # SGLang 1.0 checkpoints hybrid state only at fork points and request ends
    # by default (level 2, one state per path); the MLX auxiliary-state radix
    # path is validated on a checkpoint per prefill chunk (level 3). Unused by
    # models without recurrent or windowed state.
    --hybrid-cache-checkpoints-level 3
    # Real per-request sampling (temperature/top-p/top-k/min-p). The MLX
    # backend serves greedy argmax for every request unless this is set;
    # greedy requests keep exact argmax either way.
    --mlx-enable-sampling
)

[[ -n "$TOKENIZER" ]] && CMD+=($TOKENIZER)
[[ -n "$CHAT_TEMPLATE" ]] && CMD+=($CHAT_TEMPLATE)
[[ -n "$REASONING" ]] && CMD+=($REASONING)
[[ -n "$WARMUP" ]] && CMD+=($WARMUP)
# Radix checkpoints are what the slot budget buys; with the radix cache off the
# sizer keeps one slot per running request, and reserving 64 snapshots there
# (4 GB on qwen36) leaves a 0.45 memory fraction a 470-token pool.
[[ -n "$AUX_SLOTS" && "$HYBRID_AUX" == 1 && " $EXTRA_ARGS " != *" --disable-radix-cache "* ]] \
    && CMD+=(--max-mamba-cache-size "$AUX_SLOTS")
[[ -n "$AUX_PATH_STATES" ]] && CMD+=(--mamba-max-states-per-path "$AUX_PATH_STATES")
[[ -n "${SAMPLING_FALLBACK:-}" ]] && CMD+=(--sampling-defaults-fallback "$SAMPLING_FALLBACK")
[[ -n "${SAMPLING_NO_THINKING:-}" ]] && CMD+=(--sampling-defaults-no-thinking "$SAMPLING_NO_THINKING")
[[ -n "${TEMPLATE_KWARGS:-}" ]] && CMD+=(--default-chat-template-kwargs "$TEMPLATE_KWARGS")
# Hybrid presets keep the pipelined (overlap) decode loop under the radix
# cache (patch 028): 5-25 % more decode tok/s than the normal loop, with a
# finish-time checkpoint that resumes bit-equal to it on every preset
# (benchmarks/perf/2026-11-10/). SGLANG_MLX_HYBRID_OVERLAP=0 restores the
# normal loop; the commit flag is inert there (nothing is chained).
# Radix-off launches already run the overlap loop and stay untouched.
if [[ "$HYBRID_AUX" == 1 && " $EXTRA_ARGS " != *" --disable-radix-cache "* ]]; then
    export SGLANG_MLX_HYBRID_OVERLAP="${SGLANG_MLX_HYBRID_OVERLAP:-1}"
    export SGLANG_MLX_COMMIT_CHAINED="${SGLANG_MLX_COMMIT_CHAINED:-1}"
fi
[[ -n "$EXTRA_ARGS" ]] && CMD+=($EXTRA_ARGS)

exec "${CMD[@]}"
