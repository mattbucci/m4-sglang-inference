#!/bin/bash
# Qwen4 drafting cycles with the preset's verify kernels (gdn, hc) against the same plus patch 097's
# MoE verify rows (moe), A B B A; then the one-row census with 097's router kernel.   bash cycles.sh
cd "$(dirname "$0")/../../../.."
source ~/miniforge3/etc/profile.d/conda.sh && conda activate sglang-100-qwen4
source scripts/bench/quiet_gpu.sh && quiet_begin >/dev/null 2>&1
D=benchmarks/perf/2026-12-20/qwen4-router-kernel
for arm in a1:gdn,hc b1:gdn,hc,moe b2:gdn,hc,moe a2:gdn,hc; do
  name=${arm%%:*}; vk=${arm#*:}
  echo "== $name $vk"
  SGLANG_USE_MLX=1 MLX_MAX_MB_PER_BUFFER=200 python scripts/bench/qwen4_draft_cost_probe.py --lazy \
      --verify-kernels $vk --depths 1024,8192 --out $D/cycles-$name.json 2>&1 | grep -v -i warning | grep -E "^==|plain|lazy"
done
echo "== census"
SGLANG_USE_MLX=1 MLX_MAX_MB_PER_BUFFER=200 python scripts/bench/mlx_decode_census.py --model mlx-community/Qwen4-35B-A3B-4bit \
    --depths 24,8192 --no-knockouts --fuse moe_router,decode_linears,qwen4_hc,qwen4_gdn,qwen4_moe,qwen4_qsa \
    --out $D/census-097.json 2>&1 | grep -E "==|pipelined|graph"
quiet_end >/dev/null 2>&1
echo CYCLES-DONE
