#!/bin/bash
# Changes 099 and 100 on the served qwen4 preset, with the shipped draft-policy table:
#   base      the preset as shipped (the MTP head keeps the whole prompt)
#   bounded   SGLANG_MLX_MTP_HISTORY_ROWS=4096 (099: the head keeps a bounded history)
#   rows      bounded, plus SGLANG_MLX_QWEN4_QSA_VERIFY_ROWS=1 (100: verify rows select through the kernels)
# Order base, bounded, rows, rows, bounded, base. 256K recipe. Each arm: decode_ab greedy (two runs a depth)
# and sampled (three), six depths from 0.5K to 122K, then the six-prompt mix. Every arm waits for an idle
# desk and records the desktop's state before and after.
#   bash ab.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-head-history
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
DEEP=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024)
DEPTHS=512,4096,8192,32768,65536,131072
SAMPLED='{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
trap quiet_end EXIT
echo "ab queued $(date '+%m-%d %H:%M')"
for arm in base1 bounded1 rows1 rows2 bounded2 base2; do
    quiet_wait 43200 || { echo "  $arm: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 40
    echo "--- $arm $(date +%H:%M) $(quiet_state)"
    case $arm in
        base*)    EXTRA=() ;;
        bounded*) EXTRA=(SGLANG_MLX_MTP_HISTORY_ROWS=4096) ;;
        rows*)    EXTRA=(SGLANG_MLX_MTP_HISTORY_ROWS=4096 SGLANG_MLX_QWEN4_QSA_VERIFY_ROWS=1) ;;
    esac
    serve_arm qwen4 $B/logs/$arm-serve.log "${DEEP[@]}" ${EXTRA[@]+"${EXTRA[@]}"} > /dev/null || { echo "  $arm: boot failed"; continue; }
    echo "  $(grep -v server_args $B/logs/$arm-serve.log | grep -o 'head history [a-z0-9 ]*' | head -1); $(grep -v server_args $B/logs/$arm-serve.log | grep -o 'sparse-attention decode kernels enabled.*' | head -1)"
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
python scripts/bench/decode_ab.py --compare $B/base1.json $B/bounded1.json $B/rows1.json $B/rows2.json $B/bounded2.json $B/base2.json > $B/compare-greedy.md 2>&1
python scripts/bench/decode_ab.py --compare $B/base1-sampled.json $B/bounded1-sampled.json $B/rows1-sampled.json $B/rows2-sampled.json $B/bounded2-sampled.json $B/base2-sampled.json > $B/compare-sampled.md 2>&1
cat $B/compare-greedy.md $B/compare-sampled.md
echo "AB-DONE $(date '+%m-%d %H:%M')"
