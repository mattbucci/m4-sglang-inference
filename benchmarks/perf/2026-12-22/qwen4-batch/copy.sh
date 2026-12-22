#!/bin/bash
# copy_check.py on qwen4 with four slots and batched decode. SERVE_ENV= (empty) serves the preset as it ships.
# Production is stopped for the run; START_PRODUCTION=1 starts it again at the end.
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-22/qwen4-batch
TOK=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
serve_arm qwen4 $B/logs/copy-serve.log ${SERVE_ENV-MAX_RUNNING=4 SGLANG_MLX_INKLING_BATCH=1} > /dev/null || { echo "boot failed"; exit 1; }
grep -v server_args $B/logs/copy-serve.log | grep -o "MLX native batched decode enabled\|max_running_requests=[0-9]*" | sort -u | tr '\n' ';'; echo
python $B/copy_check.py --tokenizer "$TOK" --out $B/copy.json
echo "tracebacks: $(grep -v server_args $B/logs/copy-serve.log | grep -c Traceback)"
serve_stop
if [ -n "${START_PRODUCTION:-}" ]; then
    (nohup bash scripts/launch.sh qwen4 > logs/production-qwen4.log 2>&1 < /dev/null &)
    n=0; until curl -sf -m 5 http://127.0.0.1:23334/health > /dev/null || [ $n -gt 300 ]; do /bin/sleep 3; n=$((n + 3)); done
    echo "production: health $(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health) after $n s"
fi
echo "COPY-DONE $(date '+%m-%d %H:%M')"
