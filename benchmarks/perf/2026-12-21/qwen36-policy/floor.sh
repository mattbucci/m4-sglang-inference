#!/bin/bash
# qwen36: the adaptive policy with at least one draft a step (probe_every 1: it picks one or two, never
# none) against the policy as shipped (#72). ab.sh: one fixed draft gains 0 to 3 % on agent turns and
# loses 6 to 12 % on short code, where two drafts pay; the floor keeps the second draft. Arms, preset
# with the short pick (65,536 ids), mirrored: ship1 floora floorb ship2. Each: omp turns greedy and as
# omp sends them, the six-prompt mix, and decode_ab to 30K, where a draft barely pays.
#   bash floor.sh   (OOM guard running; detached)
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
    local out=floor-$1-$2
    [ $3 = defaults ] && out=floor-$1-sampled-$2
    python scripts/bench/mtp_head_replay.py --runs $R --thinking $2 --per-session 1 --max-tokens 256 \
        --sampling $3 --repeats $4 --log $B/logs/floor-$1-serve.log --arm $out \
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
    serve_arm qwen36 $B/logs/floor-$arm-serve.log $PICK ${extra[@]+"${extra[@]}"} > /dev/null || { echo "  $arm: boot failed"; continue; }
    replay $arm on greedy 1
    replay $arm off greedy 1
    replay $arm on defaults 2
    replay $arm off defaults 2
    python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-$arm --repeats 3 --out $B/floor-mix-$arm.json > $B/logs/floor-mix-$arm.log 2>&1
    echo "  mix: rc=$? $(tail -4 $B/logs/floor-mix-$arm.log | sed 's/^mix-[a-z0-9]* //' | tr '\n' '|')"
    python scripts/bench/decode_ab.py --port 23334 --tag $arm --tokenizer $M --contexts 512,8192,30000 --runs 2 \
        --max-tokens 256 --out $B/floor-deep-$arm.json > $B/floor-deep-$arm.out 2>&1
    echo "  deep: rc=$? $(grep -E '^\[' $B/floor-deep-$arm.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-300)"
    echo "  tracebacks: $(grep -v server_args $B/logs/floor-$arm-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
for k in on off sampled-on sampled-off; do
    python scripts/bench/mtp_head_replay.py --compare $(for a in $ARMLIST; do [ -f $B/floor-$a-$k.json ] && echo $B/floor-$a-$k.json; done) > $B/floor-compare-$k.md 2>&1
    echo "$k"; cat $B/floor-compare-$k.md
done
echo "Q36-FLOOR-DONE $(date '+%m-%d %H:%M')"
