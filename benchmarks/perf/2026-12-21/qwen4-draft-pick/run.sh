#!/bin/bash
# The MTP head's draft pick over a short list of LM-head rows (change 101, SGLANG_MLX_MTP_PICK_ROWS):
# token ids below 65,536 and the vocabulary's last 1,024, against every row (the preset before it).
# Arms pick1, base, pick2 on the 256K recipe. Each arm replays omp agent turns (mtp_head_replay.py, 256
# tokens; one turn a session with thinking on, 26 turns; 13 turns with thinking off) twice over:
# greedy (the same text in every arm, so drafts kept and speed compare turn by turn), then the way omp
# sends them (no sampling fields: temperature 1.0, top-k 20, top-p 0.95; three requests a turn).
#   bash run.sh   (OOM guard running; detached)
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
for arm in ${ARMS:-pick1:65536 base:0 pick2:65536}; do
    tag=${arm%%:*}; rows=${arm#*:}
    quiet_wait 43200 || { echo "  $tag: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 20
    echo "--- $tag $(date +%H:%M) $(quiet_state)"
    serve_arm qwen4 $B/logs/$tag-serve.log "${DEEP[@]}" SGLANG_MLX_MTP_PICK_ROWS=$rows > /dev/null || { echo "  $tag: boot failed"; continue; }
    echo "  $(grep -v server_args $B/logs/$tag-serve.log | grep -o 'MLX Qwen4 MTP head enabled.*' | sed 's/.*head history/head history/' | cut -c1-160)"
    replay $tag on greedy 1
    replay $tag off greedy 1
    replay $tag on defaults 3
    replay $tag off defaults 3
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
for kind in on off sampled-on sampled-off; do
    python scripts/bench/mtp_head_replay.py --compare $(for a in pick1 base pick2; do [ -f $B/$a-$kind.json ] && echo $B/$a-$kind.json; done) \
        > $B/compare-$kind.md 2>&1
    echo "$kind"; cat $B/compare-$kind.md
done
echo "PICK-DONE $(date '+%m-%d %H:%M')"
