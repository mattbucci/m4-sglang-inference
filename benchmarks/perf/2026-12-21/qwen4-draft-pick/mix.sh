#!/bin/bash
# Short prompts: the six-prompt mix (draft_mix_decode.py, 200 tokens, greedy and default sampling, prose
# and code) on the default preset by the pick's first range. A short prompt gives the list few ids of its
# own, so the range has to cover what the request writes. Arms base, 32,768, 65,536, then mirrored.
#   bash mix.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-draft-pick
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
for arm in ${ARMS:-base1:0 p32a:32768 p64a:65536 p64b:65536 p32b:32768 base2:0}; do
    tag=${arm%%:*}; rows=${arm#*:}
    quiet_wait 43200 || { echo "  $tag: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 15
    serve_arm qwen4 $B/logs/mix-$tag-serve.log SGLANG_MLX_MTP_PICK_ROWS=$rows > /dev/null || { echo "  $tag: boot failed"; continue; }
    python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-$tag --repeats 3 --out $B/mix-$tag.json > $B/logs/mix-$tag.log 2>&1
    echo "  $tag ($rows): rc=$? $(tail -4 $B/logs/mix-$tag.log | sed 's/^mix-[a-z0-9]* //' | tr '\n' '|') $(grep -v server_args $B/logs/mix-$tag-serve.log | grep 'lookup decode, request' | sed -n '2,$p' | grep -o '[0-9]* of [0-9]* drafted' | awk '{k+=$1; t+=$3} END {printf "kept %d/%d (%.1f%%)", k, t, 100*k/t}')"
    serve_stop
done
echo "MIX-DONE $(date '+%m-%d %H:%M')"
