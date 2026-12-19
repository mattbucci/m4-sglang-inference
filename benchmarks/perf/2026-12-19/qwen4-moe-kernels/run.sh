#!/bin/bash
# Issue #67, third port: Qwen4's MoE block on a decode row in two kernels after the router
# (SGLANG_MLX_QWEN4_MOE_KERNELS=1, qwen4_moe_kernels.py, from Rapid-MLX's affine-4 experts) on top of the
# preset (patches 030, 086, 088, 089 on).
#   1. Raw MLX: primitives a step (mlx_decode_census.py), the pipelined step's host split, gdn / moe /
#      moe / gdn; teacher-forced decode logits against the preset's (fidelity.py).
#   2. Served: decode_ab.py at 512 / 4K / 8K / 32K without a draft, base, moe, moe, base; then with the
#      MTP head, base, moe, moe, base.
#   3. Production back on :23334 as shipped.
# bash run.sh   (detached: nohup bash run.sh > run.out 2>&1 &)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen4-moe-kernels
M=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/8f55c0174eea7d6ee46ccaefdc1b59b219800209
mkdir -p "$B/logs"
source ~/miniforge3/etc/profile.d/conda.sh
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
echo "moe-kernels started $(date '+%m-%d %H:%M')"
serve_stop

conda activate sglang-100-qwen4
export MLX_MAX_MB_PER_BUFFER=200
quiet_begin
echo "  $(quiet_state)"
BASE=moe_router,decode_linears,qwen4_hc,qwen4_gdn
for fuse in $BASE $BASE,qwen4_moe; do
    tag=$(echo $fuse | sed 's/.*,//')
    python scripts/bench/mlx_decode_census.py --model mlx-community/Qwen4-35B-A3B-4bit --depths 24,8192 \
        --no-knockouts --fuse $fuse --out $B/census-$tag.json > $B/census-$tag.txt 2>&1
    echo "  census $tag rc=$? $(grep -E 'pipelined|primitives' $B/census-$tag.txt | tr -s ' ' | tr '\n' ' ' | cut -c1-300)"
done
for fuse in $BASE $BASE,qwen4_moe $BASE,qwen4_moe $BASE; do
    tag=$(echo $fuse | sed 's/.*,//')
    python benchmarks/perf/2026-12-15/qwen4-step/host_split.py --fuse $fuse --depth 24 --steps 200 \
        --out $B/host-split.jsonl > $B/logs/host-split-$tag.log 2>&1
    echo "  host split $tag rc=$? $(tail -2 $B/logs/host-split-$tag.log | tr '\n' ' ' | cut -c1-240)"
done
python $B/fidelity.py --out $B/fidelity.json > $B/fidelity.txt 2>&1
echo "  fidelity rc=$? $(tail -1 $B/fidelity.txt)"
quiet_end
unset MLX_MAX_MB_PER_BUFFER

conda activate sglang-100
serve() {   # tag, extra environment
    local tag=$1; shift
    echo "--- $tag $(date '+%m-%d %H:%M') $*"
    if ! serve_arm qwen4 $B/logs/$tag-serve.log CTX=40960 "$@" > /dev/null; then echo "  $tag: server did not come up"; return 1; fi
    grep -v server_args $B/logs/$tag-serve.log | grep -E "MoE decode kernels|GatedDeltaNet decode kernel|MTP head enabled" | sed 's/^\[[^]]*\] //' | cut -c1-170 | sort -u | sed 's/^/  /'
    quiet_begin
    echo "  $(quiet_state)"
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts 512,4096,8192,32768 \
        --runs 3 --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | tr '\n' ' ' | cut -c1-400)"
    quiet_end
    echo "  failures: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'kernels failed\|kernel failed'), tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback)"
}
serve base1 DSPARK_DRAFT= SGLANG_MLX_QWEN4_MOE_KERNELS=0
serve moe1 DSPARK_DRAFT= SGLANG_MLX_QWEN4_MOE_KERNELS=1
serve moe2 DSPARK_DRAFT= SGLANG_MLX_QWEN4_MOE_KERNELS=1
serve base2 DSPARK_DRAFT= SGLANG_MLX_QWEN4_MOE_KERNELS=0
serve mtp-base1 SGLANG_MLX_QWEN4_MOE_KERNELS=0
serve mtp-moe1 SGLANG_MLX_QWEN4_MOE_KERNELS=1
serve mtp-moe2 SGLANG_MLX_QWEN4_MOE_KERNELS=1
serve mtp-base2 SGLANG_MLX_QWEN4_MOE_KERNELS=0
python scripts/bench/decode_ab.py --compare $B/base1.json $B/moe1.json $B/moe2.json $B/base2.json > $B/compare-plain.md 2>&1
python scripts/bench/decode_ab.py --compare $B/mtp-base1.json $B/mtp-moe1.json $B/mtp-moe2.json $B/mtp-base2.json > $B/compare-mtp.md 2>&1
cat $B/compare-plain.md $B/compare-mtp.md
echo "MOE-DONE $(date '+%m-%d %H:%M')"

serve_arm qwen4 $REPO/logs/production-qwen4.log > /dev/null && echo "PRODUCTION-UP=yes $(date '+%m-%d %H:%M')" || echo "PRODUCTION-UP=no $(date '+%m-%d %H:%M')"
