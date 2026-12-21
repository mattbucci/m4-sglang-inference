#!/bin/bash
# Where production's decode goes at depth. Raw MLX reads a 13.2 ms plain step at 120K and drafting cycles of
# 23.6 to 35.3 ms (../deep-refresh/qwen4-cycles.json), yet the served preset reads 20 ms a token there.
# Two boots on the 256K recipe (CTX=262208 MEM_FRAC=0.5 CHUNKED=1024): without the MTP head (DSPARK_DRAFT=) and
# the preset as shipped. decode_ab.py, SAMPLED (temperature 1.0, top-p 0.95, top-k 20), 256 tokens, three runs a depth; deeper depths
# start from a prefix hit on the one before.   bash bisect.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-20/qwen4-deep-serving
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
quiet_begin; trap quiet_end EXIT
/bin/sleep 45
for arm in plain-sampled:DSPARK_DRAFT= head-sampled:; do
    tag=${arm%%:*}; extra=${arm#*:}
    envs=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024); [ -n "$extra" ] && envs+=($extra)
    echo "--- $tag $(date +%H:%M) ${envs[*]} $(quiet_state)"
    serve_arm qwen4 $B/logs/$tag-serve.log "${envs[@]}" > /dev/null || { echo "  $tag: boot failed"; continue; }
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts 32768,65536,131072 \
        --runs 3 --max-tokens 256 --extra-body '{"temperature": 1.0, "top_p": 0.95, "top_k": 20}' --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | tr '\n' ' ' | cut -c1-420)"
    grep -v server_args $B/logs/$tag-serve.log | grep "MLX lookup decode, request" | sed 's/^\[[^]]*\] //; s/request [0-9a-f]*: //' | cut -c1-200
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback)"
    serve_stop
done
echo "SAMPLED-DONE $(date +%H:%M)"
