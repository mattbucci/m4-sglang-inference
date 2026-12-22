#!/bin/bash
# qwen36: at least one draft a step (probe_every 1) against the shipped policy on DEEP agent turns (#72).
# floor.sh's 28K point is one prompt and its arms decode different texts; a wrong draft costs most there.
# 42 omp turns, three a session, with 60,000 to 88,000 characters of messages. Arms as floor.sh, greedy with
# thinking on and off and the way omp sends them. same_text.py compares the turns whose text is the same.
#   bash deep.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen36-policy
R=evals/swebench/runs/qwen36-omp-replace-26inst-2026-12-17
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/*/ | head -1)
PICK=SGLANG_MLX_MTP_PICK_ROWS=65536
ARMLIST=${ARMS:-ship1 floora floorb ship2}
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
replay() {   # replay <arm> <on|off> <greedy|defaults> <repeats>
    local out=deep-$1-$2
    [ $3 = defaults ] && out=deep-$1-sampled-$2
    python scripts/bench/mtp_head_replay.py --runs $R --thinking $2 --per-session 3 --min-chars 60000 --max-chars 88000 --max-tokens 256 \
        --sampling $3 --repeats $4 --log $B/logs/deep-$1-serve.log --arm $out \
        --out $B/$out.json > $B/$out.out 2>&1
    echo "  $out: rc=$? $(tail -1 $B/$out.out | cut -c1-140)"
}
for arm in $ARMLIST; do
    case $arm in
        floor*) extra=('SGLANG_MLX_QWEN36_DRAFT_POLICY={"probe_every":1}') ;;
        *)     extra=() ;;
    esac
    quiet_wait 43200 || { echo "  $arm: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 15
    echo "--- $arm $(date +%H:%M) $(quiet_state)"
    serve_arm qwen36 $B/logs/deep-$arm-serve.log $PICK ${extra[@]+"${extra[@]}"} > /dev/null || { echo "  $arm: boot failed"; continue; }
    replay $arm on greedy 1
    replay $arm off greedy 1
    replay $arm on defaults 2
    echo "  tracebacks: $(grep -v server_args $B/logs/deep-$arm-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
for k in on off sampled-on; do
    python scripts/bench/mtp_head_replay.py --compare $(for a in $ARMLIST; do [ -f $B/deep-$a-$k.json ] && echo $B/deep-$a-$k.json; done) > $B/deep-compare-$k.md 2>&1
    echo "$k"; cat $B/deep-compare-$k.md
done
python3 $B/same_text.py deep ship1,ship2 floora,floorb on off | tee $B/deep-same-text.txt
echo "Q36-DEEP-DONE $(date '+%m-%d %H:%M')"
