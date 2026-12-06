#!/bin/bash
# eval_and_chart fixes, rerun under the quality tags: HumanEval's 120 s client timeout flagged T = 3's
# slow completions (30 tok/s) as a dead server and skipped the rest of its HumanEval and all of
# LAB-Bench; the needle filler was capped at 4,500 characters, so the 4K and 16K prompts were 2,048
# tokens. Sections whose cache check now fails rerun: T = 2 needle, T = 3 HumanEval, LAB-Bench and
# needle, and the plain preset's needle (tag Qwen4-35B-A3B).   bash rerun.sh <arm.sh>
set -u
source "$1"
export PORT=23340
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen4-loop; LOGS=$OUT/logs
SUM=$OUT/summary.txt
BUNDLES=$HOME/AI/models/looped-qwen4/mlx
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
echo "## rerun $(date +%H:%M)" | tee -a "$SUM"
for arm in t2 t3 plain; do
    case $arm in
        t2) envs=(DSPARK_DRAFT= QWEN4_LOOP="$BUNDLES/default_t2"); tag=Qwen4-35B-A3B-loop-t2 ;;
        t3) envs=(DSPARK_DRAFT= QWEN4_LOOP="$BUNDLES/default_t3"); tag=Qwen4-35B-A3B-loop-t3 ;;
        plain) envs=(DSPARK_DRAFT=); tag=Qwen4-35B-A3B ;;
    esac
    serve_arm qwen4 "$LOGS/re-$arm-serve.log" "${envs[@]}" || continue
    python scripts/eval/eval_and_chart.py --run --port $PORT --workers 1 --mmlu-samples 100 --humaneval-samples 20 \
        --labbench-samples 25 --needle-lengths 1024,4096,16384 --no-thinking --tag "$tag" > "$LOGS/re-$arm-quality.log" 2>&1
    echo "  $arm $(grep -E '^  [0-9.]+%|Overall|cached|: (OK|MISS)' "$LOGS/re-$arm-quality.log" | tr -s ' ' | tr '\n' ' ' | cut -c1-400)" | tee -a "$SUM"
    python - "$tag" <<'PY' | tee -a "$SUM"
import json, sys
n = json.load(open(f"benchmarks/quality/{sys.argv[1]}.json"))["needle"]
print("   needle", [(r["context"], r.get("prompt_tokens"), r["found"]) for r in n["results"]], n.get("haystack"))
PY
    echo "  tracebacks: $(grep -c Traceback "$LOGS/re-$arm-serve.log")" | tee -a "$SUM"
done
serve_stop
echo "RERUN-DONE $(date +%H:%M)" | tee -a "$SUM"
