#!/bin/bash
# knockout.py at 8K and 30K on a quiet GPU, production stopped.
set -u
cd "$(dirname "$0")/../../../.."
B=benchmarks/perf/2026-12-19/qwen4-qsa-decode
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100-qwen4
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
serve_stop
export MLX_MAX_MB_PER_BUFFER=200
quiet_begin
echo "$(quiet_state)"
for depth in 8192 30000; do
    python $B/knockout.py --depth $depth --arms base,fixsel,fixsel+ng,base --out $B/knockout.jsonl 2>&1 | grep "^{"
done
quiet_end
echo KNOCKOUT-DONE
