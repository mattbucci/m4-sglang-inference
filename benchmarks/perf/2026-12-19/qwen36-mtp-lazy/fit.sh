#!/bin/bash
# Does qwen36's MTP head pay with lazy drafts (patch 093)? The qwen36 preset on the six-prompt mix: no head,
# then the head (~/AI/models/mtp-drafts/Qwen3.6-35B-A3B-mtp) with one and two drafts fixed, lazy drafts on;
# fit.py gives ms a forward and tokens a forward.   bash fit.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-19/qwen36-mtp-lazy; LOGS=$OUT/logs
HEAD_DIR=$HOME/AI/models/mtp-drafts/Qwen3.6-35B-A3B-mtp
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
arm() {   # tag, extra environment
    local tag=$1; shift
    echo "=== $tag $(date +%H:%M) $*"
    serve_arm qwen36 "$LOGS/$tag-serve.log" "$@" > /dev/null || { echo "  $tag: BOOT FAILED"; return 1; }
    echo "  draft: $(grep -v server_args "$LOGS/$tag-serve.log" | grep -c 'MTP head enabled') lazy: $(grep -v server_args "$LOGS/$tag-serve.log" | grep -c 'lazy drafts enabled')"
    quiet_begin
    python scripts/bench/draft_mix_decode.py --port 23334 --tag $tag --out "$OUT/$tag.json" > "$LOGS/$tag.log" 2>&1
    echo "  rc=$? $(tr '\n' ' ' < "$LOGS/$tag.log" | cut -c1-200)"
    quiet_end
    echo "  tracebacks: $(grep -v server_args "$LOGS/$tag-serve.log" | grep -c Traceback)"
}
arm plain
arm k1 DSPARK_DRAFT=$HEAD_DIR SGLANG_MLX_DSPARK_DRAFTS=1 SGLANG_MLX_LAZY_DRAFTS=1
arm k2 DSPARK_DRAFT=$HEAD_DIR SGLANG_MLX_DSPARK_DRAFTS=2 SGLANG_MLX_LAZY_DRAFTS=1
arm k1-eager DSPARK_DRAFT=$HEAD_DIR SGLANG_MLX_DSPARK_DRAFTS=1 SGLANG_MLX_LAZY_DRAFTS=0
serve_stop
python3 "$REPO/benchmarks/perf/2026-12-19/qwen4-draft-refit-2/fit.py" "$OUT" | tee "$OUT/fit.txt"
echo "FIT-DONE $(date +%H:%M)"
