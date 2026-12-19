#!/bin/bash
# The tripwire instrument (bench_all_unified.py --context-list 1024,8192,32768, 64 output tokens, the
# tripwire serving recipe, MTP head on as shipped) with patch 091 off and on: off, on, on, off. Nothing saved.
set -u
cd "$(dirname "$0")/../../../.."
B=benchmarks/perf/2026-12-19/qwen4-qsa-decode
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
mkdir -p $B/tripwire
for arm in off1:0 on1:1 on2:1 off2:0; do
    tag=${arm%%:*}; flag=${arm##*:}
    serve_arm qwen4 $B/logs/tripwire-$tag-serve.log CTX=36000 MEM_FRAC=0.45 SGLANG_MLX_CACHE_LIMIT_GB=2 \
        SGLANG_MLX_NATIVE_PREFIX_CACHE=0 EXTRA_ARGS="--disable-radix-cache" SGLANG_MLX_QWEN4_QSA_KERNELS=$flag > /dev/null \
        || { echo "$tag: boot failed"; continue; }
    quiet_begin
    SGLANG_USE_MLX=1 python3 scripts/bench/bench_all_unified.py --port 23334 --name qwen4-$tag \
        --context-list 1024,8192,32768 --skip-concurrency --skip-charts --output $B/tripwire/$tag.json > $B/logs/tripwire-$tag.log 2>&1
    quiet_end
    echo "$tag: $(grep -E '^ +(1024|8192|32768) ' $B/logs/tripwire-$tag.log | tr -s ' ' | tr '\n' '|')"
done
serve_stop
echo TRIPWIRE-AB-DONE
