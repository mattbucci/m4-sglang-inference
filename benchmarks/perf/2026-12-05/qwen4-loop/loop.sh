#!/bin/bash
# Looped Qwen4 (patch 082, sliderforthewin/Looped-Qwen4-35B-A3B): the qwen4 preset with the loop
# adapter at T = 2 and T = 3 against the plain preset (MTP head off in every arm, so decode compares
# like for like). Per arm: the gates, draft_mix decode, the quality set (--no-thinking, as the plain
# and MTP runs), and chat-mode HumanEval with thinking on.   bash loop.sh <arm.sh> [arm ...]
set -u
source "$1"; shift
export PORT=23340
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen4-loop; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/summary.txt
BUNDLES=$HOME/AI/models/looped-qwen4/mlx
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
V='^VERDICT:|^THINKING (VERIFIED|DEGRADED)|passed in'
ARMS=("$@"); [ ${#ARMS[@]} -gt 0 ] || ARMS=(t2 t3 plain)
he_think() {  # chat-mode HumanEval, 20 problems, thinking on (the template's default effort)
    python - "$1" <<'EOF'
import json, sys
sys.path.insert(0, "scripts/eval")
import eval_and_chart as E
E._chat_template_kwargs = None
_post = E._post
E._post = lambda url, payload, timeout=300: _post(url, payload, timeout=1800)  # thinking answers run minutes
r = E.humaneval_eval("http://localhost:23340/v1/chat/completions", n_samples=20, max_workers=1, max_tokens=8192, mode="chat")
r = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
json.dump(r, open(f"benchmarks/perf/2026-12-05/qwen4-loop/he-think-{sys.argv[1]}.json", "w"), indent=1)
print("he_think", json.dumps(r))
EOF
}
for arm in "${ARMS[@]}"; do
    case $arm in
        t2) envs=(DSPARK_DRAFT= QWEN4_LOOP="$BUNDLES/default_t2"); tag="Qwen4-35B-A3B-loop-t2" ;;
        t3) envs=(DSPARK_DRAFT= QWEN4_LOOP="$BUNDLES/default_t3"); tag="Qwen4-35B-A3B-loop-t3" ;;
        plain) envs=(DSPARK_DRAFT=); tag="" ;;
    esac
    echo "## $arm $(date +%H:%M)" | tee -a "$SUM"
    serve_arm qwen4 "$LOGS/$arm-serve.log" "${envs[@]}" || { echo "  BOOT FAILED" | tee -a "$SUM"; continue; }
    grep -h "looped Qwen4\|MTP head" "$LOGS/$arm-serve.log" | cut -c1-140 | tee -a "$SUM"
    for p in validate thinking codegen defaults vision; do
        s=probe_$p.py; [ $p = validate ] && s=validate_capabilities.py
        python scripts/eval/$s --port $PORT > "$LOGS/$arm-$p.log" 2>&1
        printf '  %-9s rc=%d  %s\n' "$p" "$?" "$(grep -E "$V" "$LOGS/$arm-$p.log" | tail -1 | cut -c1-110)" | tee -a "$SUM"
    done
    python scripts/bench/draft_mix_decode.py --port $PORT --tag "$arm" --out "$OUT/mix-$arm.json" > "$LOGS/$arm-mix.log" 2>&1
    echo "  decode $(grep -E "greedy|defaults" "$LOGS/$arm-mix.log" | awk '{print $2"/"$3" "$4}' | tr '\n' ' ')" | tee -a "$SUM"
    if [ -n "$tag" ]; then
        python scripts/eval/eval_and_chart.py --run --port $PORT --workers 1 --mmlu-samples 100 --humaneval-samples 20 \
            --labbench-samples 25 --needle-lengths 1024,4096,16384 --no-thinking --tag "$tag" > "$LOGS/$arm-quality.log" 2>&1
        echo "  quality $(grep -E "^  [0-9.]+%|Overall" "$LOGS/$arm-quality.log" | tr -d ' ' | tr '\n' ' ')" | tee -a "$SUM"
    fi
    he_think "$arm" 2>&1 | tail -1 | tee -a "$SUM"
    echo "  tracebacks: $(grep -c Traceback "$LOGS/$arm-serve.log")" | tee -a "$SUM"
done
serve_stop
echo "LOOP-DONE $(date +%H:%M)" | tee -a "$SUM"
