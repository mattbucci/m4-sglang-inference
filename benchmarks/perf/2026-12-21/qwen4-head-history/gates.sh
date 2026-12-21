#!/bin/bash
# The qwen4 preset as shipped with changes 099 and 100: the capability gates on the default preset, then the
# README's deep decode points on the 256K recipe (one cold request a depth, 256 sampled tokens, the lengths of
# ../../2026-12-20/deep-refresh/).
#   bash gates.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-head-history
TOK=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
trap quiet_end EXIT
flags() { grep -v server_args "$1" | grep -o 'head history [a-z0-9 ]*\|sparse-attention decode kernels enabled.*' | sort -u | tr '\n' ';'; }
echo "=== gates, default preset $(date +%H:%M)"
if serve_arm qwen4 $B/logs/gates-serve.log; then
    echo "  $(flags $B/logs/gates-serve.log)"
    for probe in validate_capabilities probe_thinking probe_vision probe_codegen probe_defaults; do
        python scripts/eval/$probe.py --port 23334 > $B/logs/gate-$probe.log 2>&1
        echo "  $probe rc=$? $(grep -E 'RESULT|VERDICT|PASS|FAIL|passed' $B/logs/gate-$probe.log | tail -3 | tr '\n' '|' | cut -c1-260)"
    done
    echo "  tracebacks: $(grep -v server_args $B/logs/gates-serve.log | grep -c Traceback)"
    serve_stop
else
    echo "BOOT FAILED"
fi
quiet_wait 43200 || { echo "the desk never went quiet"; exit 1; }
quiet_begin; /bin/sleep 40
echo "=== deep, 256K recipe $(date +%H:%M) $(quiet_state)"
if serve_arm qwen4 $B/logs/deep-serve.log CTX=262208 MEM_FRAC=0.5 CHUNKED=1024; then
    echo "  $(flags $B/logs/deep-serve.log)"
    python scripts/bench/published_shape_sweep.py --port 23334 --tag qwen4-deep --contexts 1100,35300,64919,129887 \
        --tokenizer "$TOK" --max-tokens 256 --out $B/qwen4-deep.json 2>&1 | grep --line-buffered -v "^wrote"
    echo "  tracebacks: $(grep -v server_args $B/logs/deep-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
else
    echo "BOOT FAILED"
fi
echo "GATES-DONE $(date +%H:%M)"
