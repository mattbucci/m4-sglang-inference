#!/bin/bash
# qwen4 with several requests decoding in one forward on merged native caches (SGLANG_MLX_INKLING_BATCH=1,
# the path the inkling2 preset uses) against one forward a request, four slots both ways.
#   serial4   MAX_RUNNING=4, a decode step runs one forward a request
#   batch4    MAX_RUNNING=4 SGLANG_MLX_INKLING_BATCH=1
# Each arm: 1 / 2 / 4 concurrent greedy streams of 200 tokens (concurrent_decode_probe.py). The production
# server is stopped for the run and started again at the end, as the preset ships.
#   bash run.sh   (OOM guard running)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-22/qwen4-batch
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
for arm in ${ARMS:-serial4 batch4}; do
    case $arm in
        batch*) extra=(SGLANG_MLX_INKLING_BATCH=1) ;;
        *)      extra=() ;;
    esac
    echo "--- $arm $(date +%H:%M) $(quiet_state)"
    serve_arm qwen4 $B/logs/$arm-serve.log MAX_RUNNING=4 ${extra[@]+"${extra[@]}"} > /dev/null || { echo "  $arm: boot failed"; continue; }
    grep -v server_args $B/logs/$arm-serve.log | grep -o "MLX native batched decode enabled\|max_running_requests=[0-9]*" | sort -u | tr '\n' ';'; echo
    python scripts/bench/concurrent_decode_probe.py --port 23334 --streams ${STREAMS:-1,2,4} --prompt-words 180 --max-tokens 200 \
        --repeats 2 --tag $arm --out $B/$arm.json 2>&1 | tail -8
    echo "  tracebacks: $(grep -v server_args $B/logs/$arm-serve.log | grep -c Traceback); wired $(vm_stat | awk '/wired/ {printf "%.1f GB", $4*16384/1e9}')"
    serve_stop
done
if [ -z "${NO_PRODUCTION:-}" ]; then
    (nohup bash scripts/launch.sh qwen4 > logs/production-qwen4.log 2>&1 < /dev/null &)
    n=0; until curl -sf -m 5 http://127.0.0.1:23334/health > /dev/null || [ $n -gt 300 ]; do /bin/sleep 3; n=$((n + 3)); done
    echo "production: health $(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health) after $n s"
fi
echo "BATCH-DONE $(date '+%m-%d %H:%M')"
