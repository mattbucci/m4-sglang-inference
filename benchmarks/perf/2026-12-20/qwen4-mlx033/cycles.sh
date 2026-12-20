#!/bin/bash
# Qwen4 drafting-cycle costs on MLX 0.32.4 (the env) against 0.33.0 (a venv overlay on it), A B B A.
# Usage: bash cycles.sh <overlay python>
cd "$(dirname "$0")/../../../.."
source ~/miniforge3/etc/profile.d/conda.sh && conda activate sglang-100-qwen4
source scripts/bench/quiet_gpu.sh && quiet_begin >/dev/null 2>&1
D=benchmarks/perf/2026-12-20/qwen4-mlx033
for arm in a1:python b1:$1 b2:$1 a2:python; do
  name=${arm%%:*}; py=${arm#*:}
  echo "== $name $($py -c 'import mlx.core as mx; print(mx.__version__)')"
  SGLANG_USE_MLX=1 MLX_MAX_MB_PER_BUFFER=200 $py scripts/bench/qwen4_draft_cost_probe.py --lazy \
      --verify-kernels gdn,hc --depths 1024,8192 --out $D/cycles-$name.json 2>&1 | grep -v -i warning | tail -40
done
quiet_end >/dev/null 2>&1
