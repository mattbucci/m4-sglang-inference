#!/bin/bash
# v0.5.23 against v1.0.0 on one preset, mirrored (old, new, new, old): greedy decode_ab, 256 tokens.
# The old arm runs the pre-rebase tree (components/sglang-v0.5.23 on PYTHONPATH, its envs) with the
# pre-rebase launcher staged in <oldstack>/scripts.   bash stack_ab.sh <arm.sh> <oldstack-dir> <preset> [contexts]
set -u
source "$1"; OLD=$2; PRESET=$3; CONTEXTS=${4:-1024,8192,28000}
export PORT="${PORT:-23340}"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-04/v1.0.0-rebase; LOGS=$OUT/logs; mkdir -p "$LOGS"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
case $PRESET in
    gemma4) TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--gemma-4-26b-a4b-it-4bit/snapshots/*/ | head -1) ;;
    inkling2) TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Inkling-2-Mini-4bit/snapshots/*/ | head -1) ;;
    qwen36) TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/*/ | head -1) ;;
esac
serve_old() {
    serve_stop
    (cd "$OLD" && CONDA_ENV=sglang-0523 INKLING_CONDA_ENV=sglang-0523-inkling \
        PYTHONPATH="$REPO/components/sglang-v0.5.23/python" nohup bash scripts/launch.sh "$PRESET" > "$1" 2>&1 &)
    for _ in $(seq 1 300); do curl -s -m 2 "localhost:$PORT/v1/models" >/dev/null && return 0; sleep 3; done
    return 1
}
for tag in old-1 new-1 new-2 old-2; do
    log="$LOGS/ab-$PRESET-$tag-serve.log"
    if [ "${tag%%-*}" = old ]; then serve_old "$log" || { echo "$tag boot failed"; exit 1; }
    else serve_arm "$PRESET" "$log" || exit 1; fi
    grep -h "^SGLang " "$log" | head -1
    python scripts/bench/decode_ab.py --port "$PORT" --contexts "$CONTEXTS" --max-tokens 256 --runs 2 \
        --tokenizer "$TOK" --tag "$tag" --out "$OUT/ab-$PRESET-$tag.json" 2>&1 | grep "tok:"
done
serve_stop
echo AB-DONE
