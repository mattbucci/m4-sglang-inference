#!/bin/bash
# Quality-table rerun after three eval fixes (issues #54, #53, #23, #24): the needle haystack covers each
# length, chat-mode HumanEval keeps the first line's indent, and reasoning checkpoints get a 4,096-token
# answer budget (--mc-max-tokens). Each spec serves its preset on PORT and runs eval_and_chart.py; sections
# whose cache check still passes are reused.   bash sweep.sh <arm.sh> [spec ...]
set -u
source "$1"; shift
export PORT="${PORT:-23340}"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-06/quality-rerun; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/summary.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100

# name | preset | tag | eval flags | extra env
SPECS=(
  "gemma4|gemma4|Gemma4-26B|--humaneval-mode chat|"
  "gemma4-31b|gemma4-31b|Gemma4-31B|--humaneval-mode chat|"
  "qwen36|qwen36|Qwen3.6-35B-A3B|--no-thinking|"
  "qwen38|qwen36-27b|Qwen3.8-27B|--no-thinking|MODEL=mlx-community/Qwen3.8-27B-4bit"
  "qwen36-27b|qwen36-27b|Qwen3.6-27B|--no-thinking|"
  "qwopus38|qwen36-27b|Qwopus3.8-27B-Coder-Flash|--no-thinking|MODEL=$HOME/AI/models/Qwopus3.8-27B-Coder-Flash-4bit-inhouse"
  "qwen4-mtp|qwen4|Qwen4-35B-A3B-mtp|--no-thinking|"
  "coder-30b|coder-30b|Coder-30B-DWQ||"
  "qwen3-moe|qwen3-moe|Qwen3-30B-A3B-DWQ|--no-thinking|"
  "qwen3-32b|qwen3-32b|Qwen3-32B-DWQ|--no-thinking|"
  "qwen35|qwen35|Qwen3.5-27B|--no-thinking|"
  "qwen35-9b|qwen35-9b-8bit|Qwen3.5-9B-8bit|--no-thinking|"
  "devstral|devstral|Devstral-24B||"
  "nemotron-30b|nemotron-30b|Nemotron-3-Nano-30B|--mc-max-tokens 4096 --also-chat-humaneval|"
  "flint|flint|Flint-oQ8e|--mc-max-tokens 4096|"
)

orphans() {
    local p; p=$(pgrep -f "sglang::scheduler|sglang::detokenizer" 2>/dev/null | tr '\n' ' ')
    [ -n "$p" ] && { kill -9 $p 2>/dev/null; sleep 3; }
}

run_spec() {
    local name preset tag flags envs
    IFS='|' read -r name preset tag flags envs <<< "$1"
    echo "=== $name ($preset${envs:+, $envs}) $(date +%H:%M)" | tee -a "$SUM"
    orphans
    # shellcheck disable=SC2086
    if ! serve_arm "$preset" "$LOGS/$name-serve.log" $envs; then
        echo "  BOOT FAILED" | tee -a "$SUM"; serve_stop; orphans; return
    fi
    # shellcheck disable=SC2086
    PYTHONUNBUFFERED=1 python scripts/eval/eval_and_chart.py --run --port "$PORT" --workers 1 --mmlu-samples 100 \
        --humaneval-samples 20 --labbench-samples 25 --needle-lengths 1024,4096,16384 $flags --tag "$tag" \
        > "$LOGS/$name-quality.log" 2>&1
    python - "$tag" <<'PY' | tee -a "$SUM"
import json, sys
r = json.load(open(f"benchmarks/quality/{sys.argv[1]}.json"))
m, h, l, n = r.get("mmlu", {}), r.get("humaneval", {}), r.get("labbench", {}).get("_overall", {}), r.get("needle", {})
print(f"  mmlu {m.get('correct')}/{m.get('total')} (no answer {m.get('no_answer')}, budget {m.get('max_tokens')})")
print(f"  humaneval {h.get('passed')}/{h.get('total')} {h.get('mode')} extractor {h.get('extractor')}", end="")
c = r.get("humaneval_chat")
print(f"; chat {c['passed']}/{c['total']}" if c else "")
print(f"  labbench {l.get('correct')}/{l.get('total')} (no answer {l.get('no_answer')}, budget {l.get('max_tokens')})")
print("  needle", [(x["context"], x.get("prompt_tokens"), x["found"]) for x in n.get("results", [])], n.get("haystack"))
PY
    echo "  tracebacks: $(grep -c Traceback "$LOGS/$name-serve.log")  dead: $(grep -c 'server_dead\|Server appears dead' "$LOGS/$name-quality.log")" | tee -a "$SUM"
    serve_stop; orphans
}

echo "# $(date '+%Y-%m-%d %H:%M') sglang $(python -c 'import sglang;print(sglang.__version__)') port $PORT" >> "$SUM"
for spec in "${SPECS[@]}"; do
    name=${spec%%|*}
    if [ $# -gt 0 ]; then
        case " $* " in *" $name "*) ;; *) continue ;; esac
    fi
    run_spec "$spec"
done
echo "SWEEP-DONE $(date +%H:%M)" | tee -a "$SUM"
