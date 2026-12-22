#!/bin/bash
# qwen4 on four slots with batched decode: per-request answers (check.py), the gates run all at once so their
# requests share steps, the gates again one at a time, and a lone stream afterwards (drafting resumes).
# Production is stopped for the run and started again at the end with the preset as it ships.
#   bash gates.sh   (OOM guard running)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-22/qwen4-batch
TOK=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
GATES="validate_capabilities probe_thinking probe_vision probe_codegen probe_defaults"
verdict() { grep -E '^VERDICT|^THINKING |passed in' "$1" | tail -1 | cut -c1-120; }
echo "--- $(date +%H:%M) $(quiet_state)"
serve_arm qwen4 $B/logs/gates-serve.log ${SERVE_ENV:-MAX_RUNNING=4 SGLANG_MLX_INKLING_BATCH=1} > /dev/null || { echo "boot failed"; exit 1; }
grep -v server_args $B/logs/gates-serve.log | grep -o "MLX native batched decode enabled\|max_running_requests=[0-9]*" | sort -u | tr '\n' ';'; echo
python $B/check.py --tokenizer "$TOK" --out $B/check.json 2>&1 | tail -8
echo "gates, all at once:"
for g in $GATES; do python scripts/eval/$g.py --port 23334 > $B/gate-together-$g.out 2>&1 & done; wait
for g in $GATES; do echo "  $g: $(verdict $B/gate-together-$g.out)"; done
echo "gates, one at a time:"
for g in $GATES; do python scripts/eval/$g.py --port 23334 > $B/gate-$g.out 2>&1; echo "  $g: rc=$? $(verdict $B/gate-$g.out)"; done
python scripts/bench/concurrent_decode_probe.py --port 23334 --streams 4,1 --prompt-words 180 --max-tokens 200 --repeats 2 \
    --tag after --out $B/after.json 2>&1 | tail -3
python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-batch4 --repeats 2 --out $B/mix-batch4.json 2>&1 | tail -4 | tr '\n' '|'; echo
echo "tracebacks: $(grep -v server_args $B/logs/gates-serve.log | grep -c Traceback); batched steps logged: $(grep -v server_args $B/logs/gates-serve.log | grep -c 'lookup decode, request'); wired $(vm_stat | awk '/wired/ {printf "%.1f GB", $4*16384/1e9}')"
serve_stop
(nohup bash scripts/launch.sh qwen4 > logs/production-qwen4.log 2>&1 < /dev/null &)
n=0; until curl -sf -m 5 http://127.0.0.1:23334/health > /dev/null || [ $n -gt 300 ]; do /bin/sleep 3; n=$((n + 3)); done
echo "production: health $(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:23334/health) after $n s"
echo "GATES-DONE $(date '+%m-%d %H:%M')"
