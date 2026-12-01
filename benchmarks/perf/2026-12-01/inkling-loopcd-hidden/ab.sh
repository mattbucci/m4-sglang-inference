#!/bin/bash
# Served A/B of the LoopCD modes on the inkling2 preset (DSpark default): stock, hidden 0.25, logits 0.5.
# GUIDED_ONLY=1 skips the depth bench and the gates. Per arm: the depth bench (thinking replies) at 1K and 32K, then guided replies. Arms in the order
# off, hidden, logits and back. Needs scratchpad arm.sh (serve_arm / serve_stop).
#   bash ab.sh <arm.sh> <log-dir>
set -u
source "$1"; LOGS=$2; mkdir -p "$LOGS"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-01/inkling-loopcd-hidden
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-0523
arm() {
    local tag=$1; shift
    serve_arm inkling2 "$LOGS/$tag.log" "$@" || { echo "arm $tag failed to boot"; return 1; }
    grep -h "LoopCD enabled" "$LOGS/$tag.log" | tail -1
    [ -n "${GUIDED_ONLY:-}" ] || python scripts/bench/dspark_depth_decode.py --tag "$tag" --depths 1024,32768 --out "$OUT/depth-$tag.json"
    python "$OUT/guided_reply.py" --tag "$tag" --out "$OUT/guided-$tag.json"
    grep -h "lookup decode\|lookup-decode" "$LOGS/$tag.log" | tail -4 > "$OUT/lookup-$tag.txt"
}
for round in 1 2; do
    arm "stock-$round"
    arm "hidden-$round" SGLANG_MLX_INKLING_LOOPCD=1 SGLANG_MLX_INKLING_LOOPCD_MODE=hidden
    arm "logits-$round" SGLANG_MLX_INKLING_LOOPCD=1
done
[ -z "${GUIDED_ONLY:-}" ] || { serve_stop; echo AB-DONE; exit 0; }
# Gates on the hidden arm.
serve_arm inkling2 "$LOGS/hidden-gates.log" SGLANG_MLX_INKLING_LOOPCD=1 SGLANG_MLX_INKLING_LOOPCD_MODE=hidden
for g in validate_capabilities probe_thinking probe_codegen probe_defaults; do
    python scripts/eval/$g.py --port 23334 $( [ $g = probe_codegen ] && echo --max-tokens 2048 ) > "$LOGS/gate-$g.log" 2>&1; echo "$g rc=$?"; tail -3 "$LOGS/gate-$g.log"
done
serve_stop
echo AB-DONE
