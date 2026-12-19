#!/bin/bash
# variants.py on a quiet GPU: bash variants.sh <arms> <out>
set -u
cd "$(dirname "$0")/../../../.."
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100-qwen4
source scripts/bench/quiet_gpu.sh
export MLX_MAX_MB_PER_BUFFER=200   # MLX_MAX_OPS_PER_BUFFER passes through from the caller
quiet_begin
echo "$(quiet_state)"
python benchmarks/perf/2026-12-19/qwen4-moe-kernels/variants.py --arms "$1" --out "$2" ${3:+--host-delay-ms $3}
echo "rc=$?"
quiet_end
