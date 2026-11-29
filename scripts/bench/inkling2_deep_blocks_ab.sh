#!/usr/bin/env bash
# Served A/B of the depth-aware block count on inkling2's full-attention visits
# (SGLANG_MLX_INKLING_DEEP_BLOCKS), with and without the DSpark draft: one server
# per arm at a 139K context, greedy 256-token replies at each depth
# (dspark_depth_decode.py). Run with the GPU otherwise idle and the OOM guard up.
#
#   OUT=<dir> DEPTHS=32768,65536,131072 bash scripts/bench/inkling2_deep_blocks_ab.sh [arms...]
#   arms: deep-dspark stock-dspark deep-plain stock-plain (default: all four)
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${OUT:?set OUT}"
DEPTHS="${DEPTHS:-32768,65536,131072}"
mkdir -p "$OUT"
ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=(deep-dspark stock-dspark deep-plain stock-plain)
pgrep -f oom_guard.sh >/dev/null || { echo "start scripts/common/oom_guard.sh first"; exit 2; }
# Stop by the listening port and wait for the scheduler to exit: a dying server still answers
# on the port for a few seconds, and a readiness check that reaches it starts the next arm early.
stop() {
    local p; for p in $(lsof -ti tcp:23334 -sTCP:LISTEN 2>/dev/null); do kill "$p"; done
    for _ in $(seq 1 90); do lsof -ti tcp:23334 >/dev/null 2>&1 || pgrep -x "sglang::scheduler" >/dev/null || return 0; sleep 2; done
}
for arm in "${ARMS[@]}"; do
    stop
    deep=1; [ "${arm%%-*}" = stock ] && deep=0
    draft_env=(); [ "${arm##*-}" = plain ] && draft_env=(DSPARK_DRAFT=)
    env SGLANG_MLX_INKLING_DEEP_BLOCKS=$deep ${draft_env[@]+"${draft_env[@]}"} CTX=139264 \
        nohup bash "$REPO/scripts/launch.sh" inkling2 > "$OUT/serve-$arm.log" 2>&1 &
    for _ in $(seq 1 240); do curl -s -m 3 localhost:23334/v1/models 2>/dev/null | grep -q '"id":"inkling2"' && break; sleep 5; done
    (source "$REPO/scripts/common.sh" >/dev/null 2>&1; activate_venv >/dev/null 2>&1
     python "$REPO/scripts/bench/dspark_depth_decode.py" --tag "$arm" --depths "$DEPTHS" --out "$OUT/depth-$arm.json")
done
stop
