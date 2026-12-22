#!/bin/bash
# The qwen4 preset as it ships (four slots, batched decode): four 30K-token requests at once with the peak of
# wired memory, 1 / 2 / 4 streams, and the gates all at once; the server is left running as production.
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-22/qwen4-batch
TOK=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
serve_stop
(nohup bash scripts/launch.sh qwen4 > logs/production-qwen4.log 2>&1 < /dev/null &)
n=0; until curl -sf -m 5 http://127.0.0.1:23334/health > /dev/null || [ $n -gt 300 ]; do /bin/sleep 3; n=$((n + 3)); done
L=logs/production-qwen4.log
echo "--- $(date +%H:%M) health after $n s; $(quiet_state)"
grep -v server_args $L | grep -o "MLX native batched decode enabled\|max_running_requests=[0-9]*" | sort -u | tr '\n' ';'; echo
python $B/depth.py --tokenizer "$TOK"
python scripts/bench/concurrent_decode_probe.py --port 23334 --streams 1,2,4 --prompt-words 180 --max-tokens 200 --repeats 2 \
    --tag preset --out $B/preset.json 2>&1 | tail -5
for g in validate_capabilities probe_thinking probe_vision probe_codegen probe_defaults; do python scripts/eval/$g.py --port 23334 > $B/final-$g.out 2>&1 & done; wait
for g in validate_capabilities probe_thinking probe_vision probe_codegen probe_defaults; do echo "  $g: $(grep -E '^VERDICT|^THINKING |passed in' $B/final-$g.out | tail -1 | cut -c1-100)"; done
echo "tracebacks: $(grep -v server_args $L | grep -c Traceback); wired now $(vm_stat | awk '/wired/ {printf "%.1f GB", $4*16384/1e9}'); health $(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health)"
echo "FINAL-DONE $(date '+%m-%d %H:%M')"
