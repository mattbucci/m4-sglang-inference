#!/bin/bash
# qwen36 with its MTP head (one or two drafts fixed, lazy drafts) against no head: decode_ab at 512 / 4K / 8K /
# 32K and one omp turn per archived qwen36 session (qwen36-omp-allenvs-26inst-2026-12-15), thinking off and on.
# Arms plain, k1, k2, plain.   bash ab.sh   (detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen36-mtp-lazy
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/*/ | head -1)
HEAD_DIR=$HOME/AI/models/mtp-drafts/Qwen3.6-35B-A3B-mtp
R=evals/swebench/runs/qwen36-omp-allenvs-26inst-2026-12-15
mkdir -p $B/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
echo "qwen36-mtp started $(date '+%m-%d %H:%M')"
for arm in plain1: k1:DSPARK_DRAFT=$HEAD_DIR,SGLANG_MLX_DSPARK_DRAFTS=1 k2:DSPARK_DRAFT=$HEAD_DIR,SGLANG_MLX_DSPARK_DRAFTS=2 plain2:; do
    tag=${arm%%:*}; extra=${arm#*:}
    envs=(CTX=40960 SGLANG_MLX_LAZY_DRAFTS=1)
    [ -n "$extra" ] && envs+=(${extra//,/ })
    echo "--- $tag $(date '+%m-%d %H:%M') ${envs[*]}"
    serve_arm qwen36 $B/logs/$tag-serve.log "${envs[@]}" > /dev/null || { echo "  $tag: boot failed"; continue; }
    echo "  head: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'MTP head enabled')"
    quiet_begin
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts 512,4096,8192,32768 \
        --runs 3 --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | tr '\n' ' ' | cut -c1-400)"
    for mode in off on; do
        python scripts/bench/mtp_head_replay.py --runs $R --thinking $mode --per-session 1 --max-tokens 256 \
            --log $B/logs/$tag-serve.log --arm $tag-$mode --out $B/$tag-$mode.json > $B/$tag-$mode.out 2>&1
        echo "  $tag thinking $mode: $(tail -1 $B/$tag-$mode.out)"
    done
    quiet_end
    echo "  failures: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'Traceback'), peak wired: $(grep -v server_args $B/logs/$tag-serve.log | grep -o 'peak[^,]*' | tail -1)"
done
python scripts/bench/decode_ab.py --compare $B/plain1.json $B/k1.json $B/k2.json $B/plain2.json > $B/compare.md 2>&1
cat $B/compare.md
for m in off on; do python scripts/bench/mtp_head_replay.py --compare $B/plain1-$m.json $B/k1-$m.json $B/k2-$m.json $B/plain2-$m.json; done
serve_stop
echo "AB-DONE $(date '+%m-%d %H:%M')"
