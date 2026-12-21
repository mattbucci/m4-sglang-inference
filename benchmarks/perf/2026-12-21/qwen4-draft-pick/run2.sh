#!/bin/bash
# The short pick with a request's own tokens added to its rows (the build after run.sh's): token ids
# below 65,536 or 32,768, the vocabulary's last 1,024 and every id the request has used.
# Arms name:rows:kinds, kinds "g" (the greedy replays of run.sh) or "gs" (greedy, then as omp sends them).
#   bash run2.sh   (OOM guard running; detached; ARMS= to choose)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-draft-pick
R=evals/swebench/runs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
DEEP=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024)
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
replay() {   # replay <tag> <on|off> <greedy|defaults> <repeats>
    local run=qwen4-thinking-omp-26inst-2026-12-16 limit=0 out=$1-$2
    [ $2 = off ] && { run=qwen4-omp-allenvs-26inst-2026-12-15; limit=13; }
    [ $3 = defaults ] && out=$1-sampled-$2
    python scripts/bench/mtp_head_replay.py --runs $R/$run --thinking $2 --per-session 1 --limit $limit \
        --max-tokens 256 --sampling $3 --repeats $4 --log $B/logs/$1-serve.log --arm $out \
        --out $B/$out.json > $B/$out.out 2>&1
    echo "  $out: rc=$? $(tail -1 $B/$out.out | cut -c1-160)"
}
for arm in ${ARMS:-x64:65536:g x32:32768:g}; do
    tag=${arm%%:*}; rest=${arm#*:}; rows=${rest%%:*}; kinds=${rest#*:}
    quiet_wait 43200 || { echo "  $tag: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 20
    echo "--- $tag $(date +%H:%M) $(quiet_state)"
    serve_arm qwen4 $B/logs/$tag-serve.log "${DEEP[@]}" SGLANG_MLX_MTP_PICK_ROWS=$rows > /dev/null || { echo "  $tag: boot failed"; continue; }
    echo "  $(grep -v server_args $B/logs/$tag-serve.log | grep -o 'MLX Qwen4 MTP head enabled.*' | sed 's/.*head history/head history/' | cut -c1-180)"
    replay $tag on greedy 1
    replay $tag off greedy 1
    if [ $kinds = gs ]; then
        replay $tag on defaults 3
        replay $tag off defaults 3
    fi
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
echo "PICK2-DONE $(date '+%m-%d %H:%M')"
