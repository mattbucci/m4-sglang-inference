#!/bin/bash
# The cost table for the preset with change 101's short pick: no head, then one, two and three fixed
# drafts; decode_ab greedy, six depths, two runs a depth. ../qwen4-draft-policy/fit.py gives the table
# (fit-table.json), as it did before the short pick.
#   bash fit.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-policy-traces
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
DEEP=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024 SGLANG_MLX_MTP_PICK_ROWS=${PICK_ROWS:-32768})
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
for arm in fit-plain:DSPARK_DRAFT= fit-k1:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=1 \
           fit-k2:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=2 \
           fit-k3:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=3; do
    tag=${arm%%:*}; extra=${arm#*:}
    quiet_wait 43200 || { echo "  $tag: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 20
    echo "--- $tag $(date +%H:%M) $(quiet_state)"
    serve_arm qwen4 $B/logs/$tag-serve.log "${DEEP[@]}" ${extra//,/ } > /dev/null || { echo "  $tag: boot failed"; continue; }
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts 512,4096,8192,32768,65536,131072 --runs 2 \
        --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-420)"
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
python3 $REPO/benchmarks/perf/2026-12-21/qwen4-draft-policy/fit.py $B | tee $B/fit.txt
echo "FIT-DONE $(date '+%m-%d %H:%M')"
