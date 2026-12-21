#!/bin/bash
# The Qwen3.6 MTP head's draft pick over a short list (change 101 on the Qwen3.5-family head): token ids
# below SGLANG_MLX_MTP_PICK_ROWS, the added tokens and the request's own, on the qwen36 preset as served
# (MTP head, adaptive drafts). Arms base1 (every row), p32, p64, p32b, base2. Each arm: replayed omp
# agent turns from qwen36's own sessions (256 tokens, greedy, one turn a session, thinking off as the
# lane runs qwen36) and the six-prompt mix.
#   bash run.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen36-draft-pick
R=evals/swebench/runs/qwen36-omp-replace-26inst-2026-12-17
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
trap quiet_end EXIT
echo "queued $(date '+%m-%d %H:%M')"
for arm in ${ARMS:-base1:0 p32:32768 p64:65536 p32b:32768 base2:0}; do
    tag=${arm%%:*}; rows=${arm#*:}
    quiet_wait 43200 || { echo "  $tag: the desk never went quiet"; exit 1; }
    quiet_begin; /bin/sleep 15
    echo "--- $tag $(date +%H:%M) $(quiet_state)"
    serve_arm qwen36 $B/logs/$tag-serve.log SGLANG_MLX_MTP_PICK_ROWS=$rows > /dev/null || { echo "  $tag: boot failed"; continue; }
    echo "  $(grep -v server_args $B/logs/$tag-serve.log | grep -o 'MLX Qwen MTP head enabled.*' | sed 's/.*drafts picked/drafts picked/' | cut -c1-120)"
    python scripts/bench/mtp_head_replay.py --runs $R --thinking off --per-session 1 --max-tokens 256 \
        --log $B/logs/$tag-serve.log --arm $tag-off --out $B/$tag-off.json > $B/$tag-off.out 2>&1
    echo "  $tag-off: rc=$? $(tail -1 $B/$tag-off.out | cut -c1-150)"
    python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-$tag --repeats 2 --out $B/mix-$tag.json > $B/logs/mix-$tag.log 2>&1
    echo "  mix: rc=$? $(tail -4 $B/logs/mix-$tag.log | sed 's/^mix-[a-z0-9]* //' | tr '\n' '|')"
    echo "  tracebacks: $(grep -v server_args $B/logs/$tag-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
done
python scripts/bench/mtp_head_replay.py --compare $B/base1-off.json $B/p32-off.json $B/p64-off.json $B/p32b-off.json $B/base2-off.json > $B/compare-off.md 2>&1
cat $B/compare-off.md
echo "Q36-PICK-DONE $(date '+%m-%d %H:%M')"
