#!/bin/bash
# Flint's expert kernels (change 098, SGLANG_MLX_FLINT_EXPERT_KERNELS=1) against the `flint` preset, served:
# decode_ab at 512 / 4K / 8K / 32K on the 4-bit build (RecursiveSI/flint-int4), then on the preset's
# default oQ8e. Arms base, 098, 098, base for each.   bash ab.sh   (detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-20/flint-expert-kernels
mkdir -p $B/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
echo "flint-expert-kernels started $(date '+%m-%d %H:%M')"
for build in int4:RecursiveSI/flint-int4 oq8e:; do
    b=${build%%:*}; model=${build#*:}
    if [ -n "$model" ]; then hub=models--${model/\//--}; else hub=models--mlx-community--flint-oQ8e; fi
    M=$(ls -d $HOME/.cache/huggingface/hub/$hub/snapshots/*/ | head -1)
    for arm in base1:0 k1:1 k2:1 base2:0; do
        tag=$b-${arm%%:*}; flag=${arm##*:}
        envs=(CTX=40960 SGLANG_MLX_FLINT_EXPERT_KERNELS=$flag)
        [ -n "$model" ] && envs+=(MODEL=$model)
        echo "--- $tag $(date '+%m-%d %H:%M') ${envs[*]}"
        serve_arm flint $B/logs/$tag-serve.log "${envs[@]}" > /dev/null || { echo "  $tag: boot failed"; continue; }
        echo "  $(grep -v server_args $B/logs/$tag-serve.log | grep -o 'Flint expert kernels enabled.*\|Flint expert kernels: .*' | tr '\n' ';')"
        quiet_begin
        python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts 512,4096,8192,32768 \
            --runs 3 --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
        echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | sed 's/ttft.*//' | tr '\n' ' ' | cut -c1-330)"
        quiet_end
        echo "  failures: $(grep -v server_args $B/logs/$tag-serve.log | grep -c -E 'Traceback|kernels failed|differs through')"
    done
    python scripts/bench/decode_ab.py --compare $B/$b-base1.json $B/$b-k1.json $B/$b-k2.json $B/$b-base2.json > $B/compare-$b.md 2>&1
    cat $B/compare-$b.md
done
serve_stop
echo "AB-DONE $(date '+%m-%d %H:%M')"
