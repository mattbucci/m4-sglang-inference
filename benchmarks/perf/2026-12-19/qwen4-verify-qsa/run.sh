#!/bin/bash
# Issue #71: verify rows past the sparse-attention budget select and attend a row at a time through the decode kernels
# (SGLANG_MLX_QWEN4_VERIFY_QSA=1, patch 095), on the qwen4 preset (MTP head, adaptive policy, 088 to 094).
# Arms base, qsa, qsa, base: decode_ab.py at 512 / 4K / 8K / 32K,
# and one omp turn per archived session, thinking off and on (replay.sh). Production stays down.
#   bash run.sh   (detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-19/qwen4-verify-qsa
M=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/8f55c0174eea7d6ee46ccaefdc1b59b219800209
mkdir -p $B/logs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
echo "verify-qsa started $(date '+%m-%d %H:%M')"
for arm in base1:0 qsa1:1 qsa2:1 base2:0; do
    tag=${arm%%:*}; flag=${arm##*:}
    echo "--- $tag $(date '+%m-%d %H:%M') SGLANG_MLX_QWEN4_VERIFY_QSA=$flag"
    serve_arm qwen4 $B/logs/$tag-serve.log CTX=40960 SGLANG_MLX_QWEN4_VERIFY_QSA=$flag > /dev/null || { echo "  $tag: boot failed"; continue; }
    echo "  enabled line: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'sparse-attention selection True')"
    quiet_begin
    python scripts/bench/decode_ab.py --port 23334 --tag $tag --tokenizer $M --contexts 512,4096,8192,32768 \
        --runs 3 --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | tr '\n' ' ' | cut -c1-400)"
    quiet_end
    bash $B/replay.sh $tag $B/logs/$tag-serve.log
    echo "  failures: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'Traceback\|Error'), lookup summaries: $(grep -v server_args $B/logs/$tag-serve.log | grep -c 'MLX lookup decode, request')"
done
python scripts/bench/decode_ab.py --compare $B/base1.json $B/qsa1.json $B/qsa2.json $B/base2.json > $B/compare.md 2>&1
cat $B/compare.md
serve_stop
echo "QSA-DONE $(date '+%m-%d %H:%M')"
