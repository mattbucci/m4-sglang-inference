#!/bin/bash
# Issue #25: is decode on the MoE presets without Qwen4's kernels paced by the host or the GPU? The host-delay
# test (mlx_host_delay_probe.py) on qwen36 (Qwen3.6-35B-A3B, patches 030 / 031 / 037 folds) and flint
# (oQ8e, its fused MoE block), and on Qwen4 with its preset's kernels for reference.   bash run.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/moe-host-delay
source ~/miniforge3/etc/profile.d/conda.sh
source scripts/bench/quiet_gpu.sh
export SGLANG_USE_MLX=1
quiet_begin
conda activate sglang-100
python scripts/bench/mlx_host_delay_probe.py --model mlx-community/Qwen3.6-35B-A3B-4bit \
    --fuse moe_router,gdn_front,decode_linears --depths 24,8192 --out $B/qwen36.json 2>&1 | grep -E '^depth|Error|Trace' | sed 's/^/  qwen36 /'
python scripts/bench/mlx_host_delay_probe.py --model mlx-community/flint-oQ8e --fuse flint_moe --cache-limit-gb 2 \
    --depths 24,8192 --out $B/flint.json 2>&1 | grep -E '^depth|Error|Trace' | sed 's/^/  flint /'
conda activate sglang-100-qwen4
MLX_MAX_MB_PER_BUFFER=200 python scripts/bench/mlx_host_delay_probe.py --model mlx-community/Qwen4-35B-A3B-4bit \
    --fuse moe_router,decode_linears,qwen4_hc,qwen4_gdn,qwen4_moe,qwen4_qsa --depths 24,8192 --out $B/qwen4.json 2>&1 \
    | grep -E '^depth|Error|Trace' | sed 's/^/  qwen4 /'
quiet_end
echo "DELAY-DONE $(date +%H:%M)"
