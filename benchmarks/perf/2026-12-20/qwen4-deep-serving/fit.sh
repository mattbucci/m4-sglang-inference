#!/bin/bash
# Served cost of a Qwen4 forward by draft count and depth, to refit the draft policy's table
# (dspark_policy.QWEN4_STEP_MS, which stops at 8K and holds that row flat beyond it). The preset on the 256K
# recipe at no draft and one, two and three fixed drafts; decode_ab.py, greedy, 256 tokens, two runs a depth
# from 0.5K to 122K. fit.py turns the client's decode time and the server's forward counts into ms a forward.
#   bash fit.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-20/qwen4-deep-serving
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
quiet_begin; trap quiet_end EXIT
/bin/sleep 45
for arm in fit-plain:DSPARK_DRAFT= fit-k1:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=1 \
           fit-k2:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=2 \
           fit-k3:SGLANG_MLX_DSPARK_ADAPTIVE=0,SGLANG_MLX_DSPARK_DRAFTS=3; do
    tag=${arm%%:*}; extra=${arm#*:}
    envs=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024 ${extra//,/ })
    echo "--- $tag $(date +%H:%M) ${envs[*]} $(quiet_state)"
    serve_arm qwen4 $B/logs/$tag-serve.log "${envs[@]}" > /dev/null || { echo "  $tag: boot failed"; continue; }
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M \
        --contexts 512,4096,8192,32768,65536,131072 --runs 2 --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | sed 's/ (min.*//' | tr '\n' ' ' | cut -c1-420)"
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback)"
    serve_stop
done
python3 $B/fit.py $B | tee $B/fit.txt
echo "FIT-DONE $(date +%H:%M)"
