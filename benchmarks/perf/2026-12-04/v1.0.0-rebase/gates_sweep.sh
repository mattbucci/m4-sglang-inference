#!/bin/bash
# SGLang v1.0.0 rebase: basic evals on every preset whose weights are on disk --
# validate_capabilities.py plus the content-aware probes that apply, each preset
# on its defaults. Served on PORT (default 23340), not the gateway's 23334.
#   bash gates_sweep.sh <arm.sh> [preset-spec ...]
# A spec is a name below; with none given, every spec runs in order.
set -u
source "$1"; shift
export PORT="${PORT:-23340}"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-04/v1.0.0-rebase
LOGS=$OUT/logs; mkdir -p "$LOGS"
SUMMARY=$OUT/gates.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100

# name | preset | probes | extra env
SPECS=(
  "qwen36|qwen36|validate thinking vision video codegen defaults sessions|"
  "qwen4|qwen4|validate thinking codegen defaults|"
  "gemma4|gemma4|validate thinking vision video codegen defaults sessions|"
  "inkling2|inkling2|validate thinking codegen defaults|"
  "nemotron-30b|nemotron-30b|validate thinking codegen defaults|"
  "flint|flint|validate thinking codegen defaults|"
  "gemma4-31b|gemma4-31b|validate thinking vision video codegen defaults sessions|"
  "qwen36-27b|qwen36-27b|validate thinking vision video codegen defaults sessions|"
  "qwen38-27b|qwen36-27b|validate thinking vision codegen defaults|MODEL=mlx-community/Qwen3.8-27B-4bit"
  "qwopus38|qwen36-27b|validate thinking vision codegen defaults|MODEL=$HOME/AI/models/Qwopus3.8-27B-Coder-Flash-4bit-inhouse"
)

probe_args() {
    case "$1:$2" in
        flint:codegen|flint:thinking) echo "--max-tokens 4096" ;;
        flint:defaults|inkling2:codegen) echo "--max-tokens 2048" ;;
        *) echo "" ;;
    esac
}

orphans() {
    local p; p=$(pgrep -f "sglang::scheduler|sglang::detokenizer" 2>/dev/null | tr '\n' ' ')
    [ -n "$p" ] && { echo "  killing orphan workers: $p"; kill -9 $p 2>/dev/null; sleep 3; }
}

run_spec() {
    local name preset probes envs
    IFS='|' read -r name preset probes envs <<< "$1"
    echo "=== $name ($preset${envs:+, $envs})" | tee -a "$SUMMARY"
    orphans
    # shellcheck disable=SC2086
    if ! serve_arm "$preset" "$LOGS/$name-serve.log" $envs; then
        echo "  $name: SERVER FAILED TO BOOT" | tee -a "$SUMMARY"; serve_stop; orphans; return
    fi
    for probe in $probes; do
        local script=probe_$probe.py
        [ "$probe" = validate ] && script=validate_capabilities.py
        python "scripts/eval/$script" --port "$PORT" $(probe_args "$name" "$probe") \
            > "$LOGS/$name-$probe.log" 2>&1
        local rc=$?
        local verdict
        verdict=$(grep -E "^VERDICT:|^THINKING (VERIFIED|DEGRADED)|passed in|^--- .*passed|DEFAULT SAMPLING" \
            "$LOGS/$name-$probe.log" | tail -1 | cut -c1-110)
        printf "  %-9s rc=%d  %s\n" "$probe" "$rc" "$verdict" | tee -a "$SUMMARY"
    done
    serve_stop; orphans
}

echo "# $(date '+%Y-%m-%d %H:%M') sglang $(python -c 'import sglang;print(sglang.__version__)') port $PORT" >> "$SUMMARY"
for spec in "${SPECS[@]}"; do
    name=${spec%%|*}
    if [ $# -gt 0 ]; then
        case " $* " in *" $name "*) ;; *) continue ;; esac
    fi
    run_spec "$spec"
done
echo SWEEP-DONE | tee -a "$SUMMARY"
