#!/bin/bash
# Qwen4's drafts gated on the head's own probability (SGLANG_MLX_MTP_GATE): the forward carries the leading
# drafts the head gives at least the gate, read on the host before the forward is built. On the recorded
# agent turns (../qwen4-policy-traces/confidence.txt) that probability separates kept drafts from the rest
# with an AUC of 0.91, and a gate of 0.7 paid +13 % over no drafts against +8 % for the policy as shipped
# if the wait costs 1 ms. Arms (the preset with change 101's pick over 65,536 ids, 256K recipe):
#   ship    the preset (adaptive count, no gate)
#   gate    adaptive count, gate 0.7
#   fix3g   three drafts a step, gate 0.7
# in the order ship1 gate1 fix3g1 fix3g2 gate2 ship2. Each arm: replayed omp turns greedy (same text in
# every arm) and the way omp sends them (two requests a turn), thinking on and off.
#   bash run.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-draft-gate
R=evals/swebench/runs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
DEEP=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024 SGLANG_MLX_MTP_PICK_ROWS=65536)
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
replay() {   # replay <tag> <on|off> <greedy|defaults> <repeats>
    local run=qwen4-thinking-omp-26inst-2026-12-16 limit=0 out=$1-$2
    [ $2 = off ] && { run=qwen4-omp-allenvs-26inst-2026-12-15; limit=13; }
    [ $3 = defaults ] && out=$1-sampled-$2
    python scripts/bench/mtp_head_replay.py --runs $R/$run --thinking $2 --per-session 1 --limit $limit \
        --max-tokens 256 --sampling $3 --repeats $4 --log $B/logs/$1-serve.log --arm $out \
        --out $B/$out.json > $B/$out.out 2>&1
    echo "  $out: rc=$? $(tail -1 $B/$out.out | cut -c1-140)"
}
for arm in ${ARMS:-ship1 gate1 fix3g1 fix3g2 gate2 ship2}; do
    case $arm in
        gate*)  extra=(SGLANG_MLX_MTP_GATE=0.7) ;;
        fix3g*) extra=(SGLANG_MLX_MTP_GATE=0.7 SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=3) ;;
        *)      extra=() ;;
    esac
    quiet_wait 43200 || { echo "  $arm: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 15
    echo "--- $arm $(date +%H:%M) $(quiet_state)"
    serve_arm qwen4 $B/logs/$arm-serve.log "${DEEP[@]}" ${extra[@]+"${extra[@]}"} > /dev/null || { echo "  $arm: boot failed"; continue; }
    replay $arm on greedy 1
    replay $arm off greedy 1
    replay $arm on defaults 2
    replay $arm off defaults 2
    echo "  tracebacks: $(grep -v server_args $B/logs/$arm-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
for k in on off sampled-on sampled-off; do
    python scripts/bench/mtp_head_replay.py --compare $(for a in ship1 gate1 fix3g1 fix3g2 gate2 ship2; do [ -f $B/$a-$k.json ] && echo $B/$a-$k.json; done) > $B/compare-$k.md 2>&1
    echo "$k"; cat $B/compare-$k.md
done
echo "GATE-DONE $(date '+%m-%d %H:%M')"
