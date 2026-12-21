#!/bin/bash
# 1. Flint's cold decode points on the preset as shipped (change 098 on), as benchmarks/perf/2026-11-10/flint/
#    quiet-settings/ measured them: targets 1024 / 8192 / 32768, 256 sampled tokens, two servers a checkpoint
#    (oQ8e, int4, int4, oQ8e).
# 2. Qwen4's drafting cycles at depth, raw MLX (qwen4_draft_cost_probe.py --lazy, verify rows through the
#    GatedDeltaNet and hyper-connection kernels as the preset): the plain step and one to three drafts at
#    32K / 64K / 120K. The draft policy's cost table (dspark_policy.QWEN4_STEP_MS) stops at 8K.
#   bash run2.sh      (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-20/deep-refresh; LOGS=$OUT/logs
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
quiet_begin; trap quiet_end EXIT
/bin/sleep 45
for arm in oq8e-a: int4-a:MODEL=RecursiveSI/flint-int4 int4-b:MODEL=RecursiveSI/flint-int4 oq8e-b:; do
    tag=${arm%%:*}; extra=${arm#*:}
    echo "=== flint $tag $(date +%H:%M) $(quiet_state)"
    envs=(); [ -n "$extra" ] && envs+=($extra)
    serve_arm flint "$LOGS/flint-$tag-serve.log" ${envs[@]+"${envs[@]}"} > /dev/null || { echo "BOOT FAILED $tag"; continue; }
    grep -v server_args "$LOGS/flint-$tag-serve.log" | grep -c "Flint expert kernels enabled: patched 47"
    python scripts/bench/published_shape_sweep.py --port 23334 --tag "$tag" --contexts 1024,8192,32768 \
        --max-tokens 256 --out "$OUT/flint-$tag.json" 2>&1 | grep --line-buffered -v "^wrote"
    echo "  tracebacks: $(grep -c Traceback "$LOGS/flint-$tag-serve.log")"
    serve_stop
done
echo "=== qwen4 drafting cycles at depth $(date +%H:%M) $(quiet_state)"
conda activate sglang-101-qwen4
SGLANG_USE_MLX=1 MLX_MAX_MB_PER_BUFFER=200 python scripts/bench/qwen4_draft_cost_probe.py --lazy --verify-kernels gdn,hc \
    --depths 32768,65536,120000 --out "$OUT/qwen4-cycles.json" 2>&1 | grep -v -i warning | grep -E "^==|plain|lazy|parts|Error|Traceback"
echo "RUN2-DONE $(date +%H:%M) $(quiet_state)"
