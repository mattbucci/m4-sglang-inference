#!/bin/bash
# Qwen4's draft policy (change 101): a cost table fitted on the preset as shipped (changes 099 and 100) with
# the policy's exploration fields, against the shipped policy and table.
#   1. Fit: the preset on the 256K recipe at no draft and one, two and three fixed drafts; decode_ab greedy,
#      six depths from 0.5K to 122K, two runs a depth. fit.py gives the table (fit-table.json).
#   2. A/B, arms shipped, new, new, shipped. new = SGLANG_MLX_QWEN4_STEP_MS=<the table> and
#      SGLANG_MLX_QWEN4_DRAFT_POLICY='{"optimism": 16, "backoff": 10, "burst": true}'. Each arm: decode_ab
#      greedy (two runs a depth) and sampled (five), the six-prompt mix twice, then replayed omp turns
#      (mtp_head_replay.py, 256 tokens, greedy): one a session with thinking on, 13 with thinking off.
# Every arm waits for an idle desk and records the desktop's state before and after.
#   bash run.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-draft-policy
R=evals/swebench/runs
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
DEEP=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024)
DEPTHS=512,4096,8192,32768,65536,131072
SAMPLED='{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
POLICY='{"optimism": 16, "backoff": 10, "burst": true}'
trap quiet_end EXIT
begin() {
    quiet_wait 43200 || { echo "  $1: the desk never went quiet"; return 1; }
    quiet_begin; /bin/sleep 40
    echo "--- $1 $(date +%H:%M) $(quiet_state)"
}
echo "queued $(date '+%m-%d %H:%M')"
for arm in fit-plain:DSPARK_DRAFT= fit-k1:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=1 \
           fit-k2:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=2 \
           fit-k3:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=3; do
    tag=${arm%%:*}; extra=${arm#*:}
    begin $tag || exit 1
    serve_arm qwen4 $B/logs/$tag-serve.log "${DEEP[@]}" ${extra//,/ } > /dev/null || { echo "  $tag: boot failed"; continue; }
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts $DEPTHS --runs 2 \
        --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-420)"
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
python3 $B/fit.py $B | tee $B/fit.txt
TABLE=$(cat $B/fit-table.json)
for arm in shipped1 new1 new2 shipped2; do
    begin $arm || exit 1
    if [[ $arm == new* ]]; then
        serve_arm qwen4 $B/logs/$arm-serve.log "${DEEP[@]}" "SGLANG_MLX_QWEN4_STEP_MS=$TABLE" \
            "SGLANG_MLX_QWEN4_DRAFT_POLICY=$POLICY" > /dev/null || { echo "  $arm: boot failed"; continue; }
    else
        serve_arm qwen4 $B/logs/$arm-serve.log "${DEEP[@]}" > /dev/null || { echo "  $arm: boot failed"; continue; }
    fi
    python scripts/bench/decode_ab.py --port 23334 --tag $arm --tokenizer $M --contexts $DEPTHS --runs 2 \
        --max-tokens 256 --out $B/$arm.json > $B/$arm.out 2>&1
    echo "  $arm greedy: rc=$? $(grep -E '^\[' $B/$arm.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-420)"
    python scripts/bench/decode_ab.py --port 23334 --tag $arm-sampled --tokenizer $M --contexts $DEPTHS --runs 5 \
        --max-tokens 256 --extra-body "$SAMPLED" --out $B/$arm-sampled.json > $B/$arm-sampled.out 2>&1
    echo "  $arm sampled: rc=$? $(grep -E '^\[' $B/$arm-sampled.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-460)"
    python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-$arm --repeats 2 --out $B/mix-$arm.json > $B/logs/mix-$arm.log 2>&1
    echo "  $arm mix: rc=$? $(tail -4 $B/logs/mix-$arm.log | sed 's/^mix-[a-z0-9]* //' | tr '\n' '|')"
    python scripts/bench/mtp_head_replay.py --runs $R/qwen4-thinking-omp-26inst-2026-12-16 --thinking on --per-session 1 \
        --max-tokens 256 --log $B/logs/$arm-serve.log --arm $arm-on --out $B/$arm-on.json > $B/$arm-on.out 2>&1
    echo "  $arm omp turns, thinking on: $(tail -1 $B/$arm-on.out | cut -c1-200)"
    python scripts/bench/mtp_head_replay.py --runs $R/qwen4-omp-allenvs-26inst-2026-12-15 --thinking off --per-session 1 \
        --limit 13 --max-tokens 256 --log $B/logs/$arm-serve.log --arm $arm-off --out $B/$arm-off.json > $B/$arm-off.out 2>&1
    echo "  $arm omp turns, thinking off: $(tail -1 $B/$arm-off.out | cut -c1-200)"
    echo "  tracebacks: $(grep -v server_args $B/logs/$arm-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
python scripts/bench/decode_ab.py --compare $B/shipped1.json $B/new1.json $B/new2.json $B/shipped2.json > $B/compare-greedy.md 2>&1
python scripts/bench/decode_ab.py --compare $B/shipped1-sampled.json $B/new1-sampled.json $B/new2-sampled.json $B/shipped2-sampled.json > $B/compare-sampled.md 2>&1
python scripts/bench/mtp_head_replay.py --compare $B/shipped1-on.json $B/new1-on.json $B/new2-on.json $B/shipped2-on.json > $B/compare-on.md 2>&1
python scripts/bench/mtp_head_replay.py --compare $B/shipped1-off.json $B/new1-off.json $B/new2-off.json $B/shipped2-off.json > $B/compare-off.md 2>&1
cat $B/compare-greedy.md $B/compare-sampled.md $B/compare-on.md $B/compare-off.md
echo "POLICY-AB-DONE $(date '+%m-%d %H:%M')"
