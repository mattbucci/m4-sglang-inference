#!/bin/bash
# Change 099 (the MTP head keeps a bounded history, SGLANG_MLX_MTP_HISTORY_ROWS=4096) and a draft-policy table
# fitted with it, against the qwen4 preset as shipped. 256K recipe throughout.
#   1. Fit: one, two and three fixed drafts with the bounded head, decode_ab greedy at six depths from 0.5K
#      to 122K, two runs a depth. fit.py gives the table (fitb-table.json) and the share of drafts kept, to
#      set against fit.sh's arms with the whole prompt in the head.
#   2. A/B: base, new, new, base, where new is the bounded head with the fitted table
#      (SGLANG_MLX_QWEN4_STEP_MS). Each arm: decode_ab greedy and sampled at the six depths, then the
#      six-prompt mix.
# Every arm waits for the desk to be idle (quiet_wait) and records the desktop's state before and after.
#   bash ab_bounded.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-20/qwen4-deep-serving
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
DEEP=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024)
DEPTHS=512,4096,8192,32768,65536,131072
SAMPLED='{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
trap quiet_end EXIT
begin() {   # tag: wait for an idle desk, sleep the display
    quiet_wait 43200 || { echo "  $1: the desk never went quiet"; return 1; }
    quiet_begin; /bin/sleep 40
    echo "--- $1 $(date +%H:%M) $(quiet_state)"
}
echo "ab-bounded queued $(date '+%m-%d %H:%M')"
for k in 1 2 3; do
    tag=fitb-k$k
    begin $tag || exit 1
    serve_arm qwen4 $B/logs/$tag-serve.log "${DEEP[@]}" SGLANG_MLX_MTP_HISTORY_ROWS=4096 SGLANG_MLX_DSPARK_ADAPTIVE=0 \
        SGLANG_MLX_DSPARK_DRAFTS=$k > /dev/null || { echo "  $tag: boot failed"; continue; }
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts $DEPTHS --runs 2 \
        --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-420)"
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
python3 $B/fit.py $B fitb | tee $B/fitb.txt
TABLE=$(cat $B/fitb-table.json)
for arm in base1 new1 new2 base2; do
    begin $arm || exit 1
    if [[ $arm == new* ]]; then
        serve_arm qwen4 $B/logs/$arm-serve.log "${DEEP[@]}" SGLANG_MLX_MTP_HISTORY_ROWS=4096 \
            "SGLANG_MLX_QWEN4_STEP_MS=$TABLE" > /dev/null || { echo "  $arm: boot failed"; continue; }
    else
        serve_arm qwen4 $B/logs/$arm-serve.log "${DEEP[@]}" > /dev/null || { echo "  $arm: boot failed"; continue; }
    fi
    python scripts/bench/decode_ab.py --port 23334 --tag $arm --tokenizer $M --contexts $DEPTHS --runs 2 \
        --max-tokens 256 --out $B/$arm.json > $B/$arm.out 2>&1
    echo "  $arm greedy: rc=$? $(grep -E '^\[' $B/$arm.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-420)"
    python scripts/bench/decode_ab.py --port 23334 --tag $arm-sampled --tokenizer $M --contexts $DEPTHS --runs 3 \
        --max-tokens 256 --extra-body "$SAMPLED" --out $B/$arm-sampled.json > $B/$arm-sampled.out 2>&1
    echo "  $arm sampled: rc=$? $(grep -E '^\[' $B/$arm-sampled.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-460)"
    python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-$arm --out $B/mix-$arm.json > $B/logs/mix-$arm.log 2>&1
    echo "  $arm mix: rc=$? $(tail -4 $B/logs/mix-$arm.log | sed 's/^mix-[a-z0-9]* //' | tr '\n' '|')"
    echo "  tracebacks: $(grep -v server_args $B/logs/$arm-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
python scripts/bench/decode_ab.py --compare $B/base1.json $B/new1.json $B/new2.json $B/base2.json > $B/compare-greedy.md 2>&1
python scripts/bench/decode_ab.py --compare $B/base1-sampled.json $B/new1-sampled.json $B/new2-sampled.json $B/base2-sampled.json > $B/compare-sampled.md 2>&1
cat $B/compare-greedy.md $B/compare-sampled.md
echo "AB-BOUNDED-DONE $(date '+%m-%d %H:%M')"
