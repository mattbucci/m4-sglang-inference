#!/bin/bash
# qwen36 with patch 096's MoE decode kernels against without, served: the six-prompt mix and decode_ab at
# 512 / 4K / 8K / 32K. Without the MTP head (DSPARK_DRAFT=): base, 096, 096, base. Then the preset as
# shipped (head on, patch 095's policy), the same order, adding one omp turn per archived qwen36 session
# (qwen36-omp-allenvs-26inst-2026-12-15), thinking off and on.   bash ab.sh   (detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-20/qwen36-moe-kernels
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/*/ | head -1)
R=evals/swebench/runs/qwen36-omp-allenvs-26inst-2026-12-15
mkdir -p $B/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
echo "qwen36-moe-kernels started $(date '+%m-%d %H:%M')"
K=SGLANG_MLX_QWEN36_MOE_KERNELS=1
for arm in pbase1:DSPARK_DRAFT= pk1:DSPARK_DRAFT=,$K pk2:DSPARK_DRAFT=,$K pbase2:DSPARK_DRAFT= \
           hbase1: hk1:$K hk2:$K hbase2:; do
    tag=${arm%%:*}; extra=${arm#*:}
    envs=(CTX=40960)
    [ -n "$extra" ] && envs+=(${extra//,/ })
    echo "--- $tag $(date '+%m-%d %H:%M') ${envs[*]}"
    serve_arm qwen36 $B/logs/$tag-serve.log "${envs[@]}" > /dev/null || { echo "  $tag: boot failed"; continue; }
    L=$(grep -v server_args $B/logs/$tag-serve.log)
    echo "  kernels: $(echo "$L" | grep -o 'Qwen3.6 MoE decode kernels enabled.*' | head -1) head: $(echo "$L" | grep -c 'MTP head enabled')"
    quiet_begin
    python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-$tag --out $B/mix-$tag.json > $B/logs/mix-$tag.log 2>&1
    echo "  mix rc=$? $(tail -4 $B/logs/mix-$tag.log | sed 's/^mix-[a-z0-9]* //' | tr '\n' '|')"
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts 512,4096,8192,32768 \
        --runs 3 --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | tr '\n' ' ' | cut -c1-400)"
    if [[ $tag == h* ]]; then
        for mode in off on; do
            python scripts/bench/mtp_head_replay.py --runs $R --thinking $mode --per-session 1 --max-tokens 256 \
                --log $B/logs/$tag-serve.log --arm $tag-$mode --out $B/$tag-$mode.json > $B/$tag-$mode.out 2>&1
            echo "  $tag thinking $mode: $(tail -1 $B/$tag-$mode.out)"
        done
    fi
    quiet_end
    echo "  failures: $(grep -v server_args $B/logs/$tag-serve.log | grep -c -E 'Traceback|kernels failed')"
done
python scripts/bench/decode_ab.py --compare $B/pbase1.json $B/pk1.json $B/pk2.json $B/pbase2.json > $B/compare-plain.md 2>&1
python scripts/bench/decode_ab.py --compare $B/hbase1.json $B/hk1.json $B/hk2.json $B/hbase2.json > $B/compare-head.md 2>&1
cat $B/compare-plain.md $B/compare-head.md
for m in off on; do python scripts/bench/mtp_head_replay.py --compare $B/hbase1-$m.json $B/hk1-$m.json $B/hk2-$m.json $B/hbase2-$m.json; done
serve_stop
echo "AB-DONE $(date '+%m-%d %H:%M')"
