#!/bin/bash
# variants.py at MLX_MAX_OPS_PER_BUFFER 50 (MLX's own on this chip), 100, 200, 400; MLX_MAX_MB_PER_BUFFER=200.
set -u
cd "$(dirname "$0")/../../../.."
B=benchmarks/perf/2026-12-19/qwen4-moe-kernels
for ops in 50 100 200 400; do
    echo "== ops $ops"
    MLX_MAX_OPS_PER_BUFFER=$ops bash $B/variants.sh "${ARMS:-off,full-2-2,off}" $B/ops-sweep.jsonl 2>&1 | grep -v "^fusion"
done
echo OPS-SWEEP-DONE
