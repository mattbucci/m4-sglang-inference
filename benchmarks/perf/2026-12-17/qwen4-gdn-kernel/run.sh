#!/bin/bash
# Issue #67, second port: Qwen4's GatedDeltaNet on a decode row in one kernel (SGLANG_MLX_QWEN4_GDN_KERNEL=1,
# qwen4_gdn_kernels.py, from Rapid-MLX) on top of the preset (patches 086 and 088 on).
#   1. Raw MLX: primitives a step (mlx_decode_census.py), the pipelined step's host split, hc / gdn /
#      gdn / hc; teacher-forced decode logits against the preset's (fidelity.py).
#   2. Served: decode_ab.py at 512 / 4K / 8K / 32K without a draft, base, gdn, gdn, base; then with the
#      MTP head, base, gdn, gdn, base.
#   3. Production back on :23334.
# Starts after the PID given as $1 exits.   bash run.sh <pid>
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
B=$REPO/benchmarks/perf/2026-12-17/qwen4-gdn-kernel
M=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/8f55c0174eea7d6ee46ccaefdc1b59b219800209
mkdir -p "$B/logs"
source ~/miniforge3/etc/profile.d/conda.sh
source scripts/bench/quiet_gpu.sh
stop_server() {
    pkill -KILL -f "sglang.launch_server" 2>/dev/null
    pkill -KILL -f "sglang::scheduler" 2>/dev/null
    pkill -KILL -f "sglang::detokenizer" 2>/dev/null
    sleep 5
}
wait_up() {   # seconds
    local n=0
    while [ $n -lt $1 ]; do
        curl -sf -m 5 http://127.0.0.1:23334/v1/models > /dev/null 2>&1 && return 0
        sleep 5; n=$((n + 5))
    done
    return 1
}
echo "gdn-kernel started $(date '+%m-%d %H:%M')"
stop_server

conda activate sglang-100-qwen4
export MLX_MAX_MB_PER_BUFFER=200
quiet_begin
echo "  $(quiet_state)"
for fuse in moe_router,decode_linears,qwen4_hc moe_router,decode_linears,qwen4_hc,qwen4_gdn; do
    tag=$(echo $fuse | sed 's/.*,//')
    python scripts/bench/mlx_decode_census.py --model mlx-community/Qwen4-35B-A3B-4bit --depths 24,8192 \
        --no-knockouts --fuse $fuse --out $B/census-$tag.json > $B/census-$tag.txt 2>&1
    echo "  census $tag rc=$? $(grep -E 'pipelined|primitives' $B/census-$tag.txt | tr -s ' ' | tr '\n' ' ' | cut -c1-300)"
done
for fuse in moe_router,decode_linears,qwen4_hc moe_router,decode_linears,qwen4_hc,qwen4_gdn \
            moe_router,decode_linears,qwen4_hc,qwen4_gdn moe_router,decode_linears,qwen4_hc; do
    tag=$(echo $fuse | sed 's/.*,//')
    python benchmarks/perf/2026-12-15/qwen4-step/host_split.py --fuse $fuse --depth 24 --steps 200 \
        --out $B/host-split.jsonl > $B/logs/host-split-$tag.log 2>&1
    echo "  host split $tag rc=$? $(tail -2 $B/logs/host-split-$tag.log | tr '\n' ' ' | cut -c1-240)"
done
python benchmarks/perf/2026-12-17/qwen4-gdn-kernel/fidelity.py --out $B/fidelity.json > $B/fidelity.txt 2>&1
echo "  fidelity rc=$? $(tail -1 $B/fidelity.txt)"
quiet_end
unset MLX_MAX_MB_PER_BUFFER

conda activate sglang-100
serve() {   # tag, extra environment
    local tag=$1; shift
    echo "--- $tag $(date '+%m-%d %H:%M') $*"
    stop_server
    env CTX=40960 "$@" nohup bash scripts/launch.sh qwen4 > $B/logs/$tag-serve.log 2>&1 &
    if ! wait_up 900; then echo "  $tag: server did not come up"; return 1; fi
    grep -v server_args $B/logs/$tag-serve.log | grep -E "fused Qwen4 step|GatedDeltaNet decode kernel|MTP head enabled" | sed 's/^\[[^]]*\] //' | cut -c1-170 | sed 's/^/  /'
    quiet_begin
    echo "  $(quiet_state)"
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts 512,4096,8192,32768 \
        --runs 3 --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | tr '\n' ' ' | cut -c1-400)"
    quiet_end
    echo "  failures: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'kernels failed\|kernel failed'), tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback)"
}
serve base1 DSPARK_DRAFT= SGLANG_MLX_QWEN4_GDN_KERNEL=0
serve gdn1 DSPARK_DRAFT= SGLANG_MLX_QWEN4_GDN_KERNEL=1
serve gdn2 DSPARK_DRAFT= SGLANG_MLX_QWEN4_GDN_KERNEL=1
serve base2 DSPARK_DRAFT= SGLANG_MLX_QWEN4_GDN_KERNEL=0
serve mtp-base1 SGLANG_MLX_QWEN4_GDN_KERNEL=0
serve mtp-gdn1 SGLANG_MLX_QWEN4_GDN_KERNEL=1
serve mtp-gdn2 SGLANG_MLX_QWEN4_GDN_KERNEL=1
serve mtp-base2 SGLANG_MLX_QWEN4_GDN_KERNEL=0
python scripts/bench/decode_ab.py --compare $B/base1.json $B/gdn1.json $B/gdn2.json $B/base2.json > $B/compare-plain.md 2>&1
python scripts/bench/decode_ab.py --compare $B/mtp-base1.json $B/mtp-gdn1.json $B/mtp-gdn2.json $B/mtp-base2.json > $B/compare-mtp.md 2>&1
cat $B/compare-plain.md $B/compare-mtp.md
echo "GDN-DONE $(date '+%m-%d %H:%M')"

stop_server
nohup bash scripts/launch.sh qwen4 > logs/production-qwen4.log 2>&1 &
if wait_up 900; then echo "PRODUCTION-UP=yes $(date '+%m-%d %H:%M')"; else echo "PRODUCTION-UP=no $(date '+%m-%d %H:%M')"; fi
