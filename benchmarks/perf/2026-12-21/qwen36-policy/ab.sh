#!/bin/bash
# qwen36: one draft every step against the shipped adaptive policy (up to two), served (#72).
# sim.txt replays both on this run's profiles with the refitted costs: one fixed draft +2.4 to +3.6 % over
# the shipped policy on qwen36's own omp turns (15K-token prompts), which leaves undrafted steps that
# break the chain. Short prompts favour two drafts (fit.txt: 6.7 against 8.0 ms a token at 479), so the
# six-prompt mix runs in every arm too. Arms, preset with the short pick (65,536 ids), mirrored:
#   ship   SGLANG_MLX_DSPARK_ADAPTIVE=1, two drafts at most (the preset)
#   fix1   SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=1
#   bash ab.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen36-policy
R=evals/swebench/runs/qwen36-omp-replace-26inst-2026-12-17
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
PICK=SGLANG_MLX_MTP_PICK_ROWS=65536
ARMLIST=${ARMS:-ship1 fix1a fix1b ship2}
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
replay() {   # replay <arm> <on|off> <greedy|defaults> <repeats>
    local out=ab-$1-$2
    [ $3 = defaults ] && out=ab-$1-sampled-$2
    python scripts/bench/mtp_head_replay.py --runs $R --thinking $2 --per-session 1 --max-tokens 256 \
        --sampling $3 --repeats $4 --log $B/logs/ab-$1-serve.log --arm $out \
        --out $B/$out.json > $B/$out.out 2>&1
    echo "  $out: rc=$? $(tail -1 $B/$out.out | cut -c1-140)"
}
for arm in $ARMLIST; do
    case $arm in
        fix1*) extra=(SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=1) ;;
        *)     extra=() ;;
    esac
    quiet_wait 43200 || { echo "  $arm: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 15
    echo "--- $arm $(date +%H:%M) $(quiet_state)"
    serve_arm qwen36 $B/logs/ab-$arm-serve.log $PICK ${extra[@]+"${extra[@]}"} > /dev/null || { echo "  $arm: boot failed"; continue; }
    replay $arm on greedy 1
    replay $arm off greedy 1
    replay $arm on defaults 2
    replay $arm off defaults 2
    python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-$arm --repeats 3 --out $B/ab-mix-$arm.json > $B/logs/ab-mix-$arm.log 2>&1
    echo "  mix: rc=$? $(tail -4 $B/logs/ab-mix-$arm.log | sed 's/^mix-[a-z0-9]* //' | tr '\n' '|')"
    echo "  tracebacks: $(grep -v server_args $B/logs/ab-$arm-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
for k in on off sampled-on sampled-off; do
    python scripts/bench/mtp_head_replay.py --compare $(for a in $ARMLIST; do [ -f $B/ab-$a-$k.json ] && echo $B/ab-$a-$k.json; done) > $B/compare-$k.md 2>&1
    echo "$k"; cat $B/compare-$k.md
done
echo "Q36-AB-DONE $(date '+%m-%d %H:%M')"
