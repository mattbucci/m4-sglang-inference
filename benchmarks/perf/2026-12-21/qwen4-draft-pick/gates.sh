#!/bin/bash
# The qwen4 preset as shipped with change 101 (the short pick on by default):
#   1. the capability gates on the default preset, and the six-prompt mix (draft_mix_decode.py)
#   2. the regression tripwire at 1K / 8K / 32K against benchmarks/baselines.json (compare only)
#   3. on the 256K recipe: the README's deep decode points (one cold request a depth, 256 sampled
#      tokens), then replayed omp agent turns the way omp sends them (three requests a turn)
#   bash gates.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-draft-pick
R=evals/swebench/runs
TOK=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh; source scripts/bench/quiet_gpu.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
trap quiet_end EXIT
flags() { grep -v server_args "$1" | grep -o 'head history [a-z0-9 ]*, drafts picked over [a-z0-9 ,]*' | sort -u | tr '\n' ';'; }
quiet_wait 43200 || { echo "the desk never went quiet"; exit 1; }
quiet_begin; /bin/sleep 20
echo "=== gates, default preset $(date +%H:%M) $(quiet_state)"
if serve_arm qwen4 $B/logs/gates-serve.log; then
    echo "  $(flags $B/logs/gates-serve.log)"
    for probe in validate_capabilities probe_thinking probe_vision probe_codegen probe_defaults; do
        python scripts/eval/$probe.py --port 23334 > $B/logs/gate-$probe.log 2>&1
        echo "  $probe rc=$? $(grep -E 'RESULT|VERDICT|PASS|FAIL|passed' $B/logs/gate-$probe.log | tail -3 | tr '\n' '|' | cut -c1-260)"
    done
    python scripts/bench/draft_mix_decode.py --port 23334 --tag mix-default --repeats 2 --out $B/mix-default.json > $B/logs/mix-default.log 2>&1
    echo "  mix: rc=$? $(tail -4 $B/logs/mix-default.log | sed 's/^mix-[a-z0-9]* //' | tr '\n' '|')"
    echo "  tracebacks: $(grep -v server_args $B/logs/gates-serve.log | grep -c Traceback)"
    serve_stop
else
    echo "BOOT FAILED"
fi
echo "=== tripwire $(date +%H:%M)"
bash scripts/bench/bench_regression.sh arm qwen4 > $B/logs/tripwire.log 2>&1
echo "  tripwire rc=$? $(grep -E 'PASS|REGRESSION|WARN|tok/s|NOT-COMPARED' $B/logs/tripwire.log | tail -6 | tr '\n' '|' | cut -c1-420)"
serve_stop
quiet_wait 43200 || { echo "the desk never went quiet"; exit 1; }
quiet_begin; /bin/sleep 20
echo "=== deep and agent turns, 256K recipe $(date +%H:%M) $(quiet_state)"
if serve_arm qwen4 $B/logs/deep-serve.log CTX=262208 MEM_FRAC=0.5 CHUNKED=1024; then
    echo "  $(flags $B/logs/deep-serve.log)"
    python scripts/bench/published_shape_sweep.py --port 23334 --tag qwen4-deep --contexts 1100,35300,64919,129887 \
        --tokenizer "$TOK" --max-tokens 256 --out $B/qwen4-deep.json 2>&1 | grep --line-buffered -v "^wrote"
    python scripts/bench/mtp_head_replay.py --runs $R/qwen4-thinking-omp-26inst-2026-12-16 --thinking on --per-session 1 \
        --max-tokens 256 --sampling defaults --repeats 3 --log $B/logs/deep-serve.log --arm x32-sampled-on \
        --out $B/x32-sampled-on.json > $B/x32-sampled-on.out 2>&1
    echo "  x32-sampled-on: rc=$? $(tail -1 $B/x32-sampled-on.out | cut -c1-160)"
    python scripts/bench/mtp_head_replay.py --runs $R/qwen4-omp-allenvs-26inst-2026-12-15 --thinking off --per-session 1 --limit 13 \
        --max-tokens 256 --sampling defaults --repeats 3 --log $B/logs/deep-serve.log --arm x32-sampled-off \
        --out $B/x32-sampled-off.json > $B/x32-sampled-off.out 2>&1
    echo "  x32-sampled-off: rc=$? $(tail -1 $B/x32-sampled-off.out | cut -c1-160)"
    echo "  tracebacks: $(grep -v server_args $B/logs/deep-serve.log | grep -c Traceback); end $(quiet_state)"
    serve_stop
else
    echo "BOOT FAILED"
fi
echo "GATES-DONE $(date +%H:%M)"
