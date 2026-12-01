#!/bin/bash
# After patch 075: gates on gemma4 and inkling2 at their new defaults, streams on inkling2 with early submission off
# and on, and the same A/B on the dense Qwen3.8-27B with its DSpark draft.   bash gates_and_arms.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-01/moe-step; mkdir -p "$OUT/gates"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
gates() {
    local preset=$1; shift
    for g in "$@"; do
        python scripts/eval/$g.py --port 23334 $( [ $g = probe_codegen ] && [ $preset = inkling2 ] && echo --max-tokens 2048 ) > "$OUT/gates/$preset-$g.log" 2>&1
        echo "$preset $g rc=$? $(tail -1 "$OUT/gates/$preset-$g.log" | cut -c1-160)"
    done
}
serve_arm gemma4 "$LOGS/g4-gates.log" || exit 1
grep -h "submission in parts" "$LOGS/g4-gates.log" | tail -1
gates gemma4 validate_capabilities probe_thinking probe_vision probe_codegen probe_defaults
serve_arm inkling2 "$LOGS/ink-gates.log" || exit 1
grep -h "submission in parts" "$LOGS/ink-gates.log" | tail -1
gates inkling2 validate_capabilities probe_thinking probe_codegen probe_defaults
for tag in parts5-a parts1-a parts1-b parts5-b; do
    serve_arm inkling2 "$LOGS/ink-streams-$tag.log" SGLANG_MLX_DECODE_SUBMIT_PARTS=${tag:5:1} || exit 1
    python scripts/bench/concurrent_decode_probe.py --port 23334 --streams 1,2,4 --max-tokens 256 --repeats 2 \
        --tag "$tag" --out "$OUT/inkling2-streams-$tag.json" 2>&1 | tail -4
done
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen3.8-27B-4bit/snapshots/*/ | head -1)
for tag in parts1-1 parts5-1 parts5-2 parts1-2; do
    SERVED=qwen36-27b serve_arm qwen36-27b "$LOGS/q38-$tag.log" MODEL=mlx-community/Qwen3.8-27B-4bit SGLANG_MLX_DECODE_SUBMIT_PARTS=${tag:5:1} || exit 1
    python scripts/bench/decode_ab.py --port 23334 --contexts 1024 --max-tokens 256 --runs 3 \
        --tokenizer "$TOK" --tag "$tag" --out "$OUT/qwen38-27b-$tag.json" 2>&1 | grep "tok:"
done
serve_stop
echo AB-DONE
