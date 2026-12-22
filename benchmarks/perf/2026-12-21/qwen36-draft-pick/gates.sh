#!/bin/bash
# The qwen36 gates on the preset's defaults with the short draft pick (SGLANG_MLX_MTP_PICK_ROWS=65536).
#   bash gates.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen36-draft-pick
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
mkdir -p $B/logs
serve_arm qwen36 $B/logs/gates-serve.log || { echo "GATES-DONE boot failed"; exit 1; }
echo "pick log lines: $(grep -v server_args $B/logs/gates-serve.log | grep -c 'drafts picked over token ids below 65536')"
for g in validate_capabilities probe_thinking probe_vision probe_video probe_codegen probe_defaults probe_sessions; do
    python scripts/eval/$g.py --port 23334 > $B/gate-$g.out 2>&1
    rc=$?
    echo "$g: rc=$rc $(grep -E '^VERDICT|^THINKING |passed in' $B/gate-$g.out | tail -1 | cut -c1-160)"
done
echo "tracebacks: $(grep -v server_args $B/logs/gates-serve.log | grep -c Traceback)"
serve_stop
echo "GATES-DONE $(date '+%m-%d %H:%M')"
