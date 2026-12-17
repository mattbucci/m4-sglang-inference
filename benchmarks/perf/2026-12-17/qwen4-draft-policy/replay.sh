#!/bin/bash
# One omp turn per archived session (mtp_head_replay.py, 256 tokens, greedy), thinking off and on, against
# the qwen4 preset serving on :23334 whose log is $2; arm name $1.   bash replay.sh <arm> <server log>
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-17/qwen4-draft-policy
R=evals/swebench/runs
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/quiet_gpu.sh
quiet_begin
echo "  $(quiet_state)"
for mode in off on; do
    if [ $mode = off ]; then src=$R/qwen4-omp-allenvs-26inst-2026-12-15; else src=$R/qwen4-thinking-omp-26inst-2026-12-16; fi
    python scripts/bench/mtp_head_replay.py --runs $src --thinking $mode --per-session 1 --max-tokens 256 \
        --log "$2" --arm $1-$mode --out $B/$1-$mode.json > $B/$1-$mode.out 2>&1
    echo "  $1 thinking $mode: $(tail -1 $B/$1-$mode.out)"
done
quiet_end
echo "REPLAY-DONE $1 $(date +%H:%M)"
