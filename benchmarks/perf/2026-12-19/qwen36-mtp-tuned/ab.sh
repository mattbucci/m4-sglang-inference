#!/bin/bash
# qwen36 with its MTP head: the adaptive policy tuned for short agent turns (patch 095: a 16K row, prior weight 8,
# a probe every 8 steps; 0 to 2 drafts, lazy drafts, undrafted steps chained) against two drafts fixed
# (lazy drafts): the six-prompt mix, decode_ab at 512 / 4K / 8K /
# 32K and one omp turn per archived qwen36 session (qwen36-omp-allenvs-26inst-2026-12-15), thinking off and on.
# Arms tuned, k2, tuned, k2.   bash ab.sh   (detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen36-mtp-tuned
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/*/ | head -1)
HEAD_DIR=$HOME/AI/models/mtp-drafts/Qwen3.6-35B-A3B-mtp
R=evals/swebench/runs/qwen36-omp-allenvs-26inst-2026-12-15
mkdir -p $B/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
echo "qwen36-tuned started $(date '+%m-%d %H:%M')"
A=DSPARK_DRAFT=$HEAD_DIR,SGLANG_MLX_DSPARK_DRAFTS=2,SGLANG_MLX_DSPARK_ADAPTIVE=1,SGLANG_MLX_LOOKUP_CHAIN=1
K=DSPARK_DRAFT=$HEAD_DIR,SGLANG_MLX_DSPARK_DRAFTS=2
for arm in tuned1:$A k2a:$K tuned2:$A k2b:$K; do
    tag=${arm%%:*}; extra=${arm#*:}
    envs=(CTX=40960 SGLANG_MLX_LAZY_DRAFTS=1)
    [ -n "$extra" ] && envs+=(${extra//,/ })
    echo "--- $tag $(date '+%m-%d %H:%M') ${envs[*]}"
    serve_arm qwen36 $B/logs/$tag-serve.log "${envs[@]}" > /dev/null || { echo "  $tag: boot failed"; continue; }
    echo "  head: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'MTP head enabled')"
    echo "  policy: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'adaptive draft count') chain: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'lookup chain enabled')"
    quiet_begin
    python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-$tag --out $B/mix-$tag.json > $B/logs/mix-$tag.log 2>&1
    echo "  mix rc=$? $(tail -4 $B/logs/mix-$tag.log | sed 's/^mix-[a-z0-9]* //' | tr '\n' '|')"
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
python scripts/bench/decode_ab.py --compare $B/tuned1.json $B/k2a.json $B/tuned2.json $B/k2b.json > $B/compare.md 2>&1
cat $B/compare.md
for m in off on; do python scripts/bench/mtp_head_replay.py --compare $B/tuned1-$m.json $B/k2a-$m.json $B/tuned2-$m.json $B/k2b-$m.json; done
serve_stop
echo "AB-DONE $(date '+%m-%d %H:%M')"
