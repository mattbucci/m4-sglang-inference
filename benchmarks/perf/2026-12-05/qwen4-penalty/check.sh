#!/bin/bash
# Patch 083 served: the qwen4 preset (MTP head drafting) decoding the card's non-thinking profile with
# and without its presence penalty, against the preset with the head off (what a penalized request
# decoded at before 083, when penalties turned lookup decode off). Lookup-decode requests are counted
# from the serve log per mode. The preset passes the card's profile for thinking-off requests that
# send no sampling field (patch 084), so the base run's "defaults" mode decodes at it too.
#   bash check.sh <arm.sh>
set -u
source "$1"
export PORT=23340
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen4-penalty; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/summary.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
NT='nothink={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "presence_penalty": 1.5}'
NT0='nothink-nopenalty={"temperature": 0.7, "top_p": 0.8, "top_k": 20}'
echo "# $(date '+%Y-%m-%d %H:%M') qwen4 penalties under lookup decode" | tee -a "$SUM"
for arm in mtp plain; do
    envs=(); [ $arm = plain ] && envs=(DSPARK_DRAFT=)
    serve_arm qwen4 "$LOGS/$arm-serve.log" "${envs[@]+"${envs[@]}"}" || exit 1
    echo "  $(grep -h 'thinking off take default sampling' "$LOGS/$arm-serve.log" | cut -c1-200)" | tee -a "$SUM"
    n0=0
    for m in base "$NT" "$NT0"; do
        name=${m%%=*}; extra=(); [ "$m" = base ] || extra=(--only-modes --mode "$m")
        python scripts/bench/draft_mix_decode.py --port $PORT --tag "$arm" --repeats 2 --out "$OUT/mix-$arm-$name.json" \
            "${extra[@]+"${extra[@]}"}" > "$LOGS/$arm-$name.log" 2>&1
        n1=$(grep -c 'lookup decode, request' "$LOGS/$arm-serve.log")
        echo "  $arm $(awk '{printf "%s/%s %s  ", $2, $3, $4}' "$LOGS/$arm-$name.log") lookup-decode requests $((n1 - n0))" | tee -a "$SUM"
        n0=$n1
    done
    echo "  tracebacks: $(grep -c Traceback "$LOGS/$arm-serve.log")" | tee -a "$SUM"
done
serve_stop
echo "PENALTY-DONE $(date +%H:%M)" | tee -a "$SUM"
