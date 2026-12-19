#!/bin/bash
# The qwen4 preset (patches 088 to 092, the Dec 7 MTP head, SGLANG_MLX_LOOKUP_CHAIN=1) on the six-prompt mix at fixed draft counts, to refit
# the adaptive policy's step costs (dspark_policy.QWEN4_STEP_MS): no draft, one, two and three drafts
# fixed, then the adaptive policy as shipped. fit.py turns the client's decode time and the server's
# forward counts into ms a forward.   bash fit.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-19/qwen4-draft-refit; LOGS=$OUT/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
arm() {   # tag, extra environment
    local tag=$1; shift
    echo "=== $tag $(date +%H:%M) $*"
    serve_arm qwen4 "$LOGS/$tag-serve.log" "$@" > /dev/null || { echo "  $tag: BOOT FAILED"; return 1; }
    quiet_begin
    echo "  $(quiet_state)"
    python scripts/bench/draft_mix_decode.py --port 23334 --tag $tag --out "$OUT/$tag.json" > "$LOGS/$tag.log" 2>&1
    echo "  rc=$? $(tr '\n' ' ' < "$LOGS/$tag.log" | cut -c1-200)"
    quiet_end
    echo "  tracebacks: $(grep -v server_args "$LOGS/$tag-serve.log" | grep -c Traceback)"
}
arm plain DSPARK_DRAFT=
arm k1 SGLANG_MLX_LOOKUP_CHAIN=1 SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=1
arm k2 SGLANG_MLX_LOOKUP_CHAIN=1 SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=2
arm k3 SGLANG_MLX_LOOKUP_CHAIN=1 SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=3
arm adaptive SGLANG_MLX_LOOKUP_CHAIN=1
python3 "$OUT/fit.py" "$OUT" | tee "$OUT/fit.txt"
echo "FIT-DONE $(date +%H:%M)"
