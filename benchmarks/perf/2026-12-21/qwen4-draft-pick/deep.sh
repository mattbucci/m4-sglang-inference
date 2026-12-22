#!/bin/bash
# The README's deep decode points for qwen4 on the shipped pick (65,536 ids) and the 256K recipe: one cold
# request a depth, 256 sampled tokens, two passes on two servers. (qwen4-deep.json is the same at 32,768.)
#   bash deep.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-draft-pick
TOK=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
trap quiet_end EXIT
for t in a b; do
    quiet_wait 43200 || { echo "the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 15
    echo "--- $t $(date +%H:%M) $(quiet_state)"
    serve_arm qwen4 $B/logs/deep64-$t-serve.log CTX=262208 MEM_FRAC=0.5 CHUNKED=1024 > /dev/null || { echo "  $t: boot failed"; continue; }
    grep -v server_args $B/logs/deep64-$t-serve.log | grep -o 'drafts picked over [a-z0-9 ,]*' | sort -u
    python scripts/bench/published_shape_sweep.py --port 23334 --tag qwen4-deep64-$t --contexts 1100,35300,64919,129887 \
        --tokenizer "$TOK" --max-tokens 256 --out $B/qwen4-deep64-$t.json 2>&1 | grep -v "^wrote"
    echo "  tracebacks: $(grep -v server_args $B/logs/deep64-$t-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
echo "DEEP64-DONE $(date '+%m-%d %H:%M')"
