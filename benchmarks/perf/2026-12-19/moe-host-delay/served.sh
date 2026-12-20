#!/bin/bash
# qwen36 served (preset as shipped, no draft) on decode_ab at 512 / 4K / 8K / 32K, to set against the raw-MLX
# step of mlx_host_delay_probe.py at the same depths.   bash served.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/moe-host-delay
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/*/ | head -1)
mkdir -p $B/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
serve_arm qwen36 $B/logs/qwen36-serve.log CTX=40960 > /dev/null || { echo "boot failed"; exit 1; }
quiet_begin
python scripts/bench/decode_ab.py --port 23334 --tag qwen36 --tokenizer $M --contexts 512,4096,8192,32768 \
    --runs 3 --max-tokens 256 --out $B/qwen36-served.json > $B/qwen36-served.out 2>&1
grep -E '^\[' $B/qwen36-served.out
quiet_end
serve_stop
conda activate sglang-100
SGLANG_USE_MLX=1 python scripts/bench/mlx_host_delay_probe.py --model mlx-community/Qwen3.6-35B-A3B-4bit \
    --fuse moe_router,gdn_front,decode_linears --depths 512,4096,8192,32768 --delays 0 --steps 96 \
    --out $B/qwen36-raw.json 2>&1 | grep -E '^depth|Error|Trace'
echo "SERVED-DONE $(date +%H:%M)"
