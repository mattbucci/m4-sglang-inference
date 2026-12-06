#!/bin/bash
# Follow-up to loop.sh. T = 2 missed the quality set's needle at every length while T = 3 and the plain
# preset found it at 4K and 16K; T = 3's run had skipped LAB-Bench (a transient connection error set
# eval_and_chart's server-dead flag). Needle answers captured on a fresh T = 2 server, again after the
# LAB-Bench prompts, and on T = 3 and plain; then T = 3's LAB-Bench and T = 2's needle rerun under the
# quality tags.   bash followup.sh <arm.sh>
set -u
source "$1"
export PORT=23340
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen4-loop; LOGS=$OUT/logs
SUM=$OUT/summary.txt
BUNDLES=$HOME/AI/models/looped-qwen4/mlx
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
lab() {  # the quality run's LAB-Bench phase: 7 benchmarks x 25, thinking off
    python - <<'PY'
import sys
sys.path.insert(0, "scripts/eval")
import eval_and_chart as E
E._chat_template_kwargs = {"enable_thinking": False}
for b in ("LitQA2", "DbQA", "SuppQA", "TableQA", "ProtocolQA", "SeqQA", "CloningScenarios"):
    r = E.labbench_eval("http://localhost:23340/v1/chat/completions", b, n_samples=25, max_workers=1)
    print(b, {k: v for k, v in r.items() if not isinstance(v, (list, dict))}, flush=True)
PY
}
echo "## followup $(date +%H:%M)" | tee -a "$SUM"
serve_arm qwen4 "$LOGS/fu-t2-serve.log" DSPARK_DRAFT= QWEN4_LOOP="$BUNDLES/default_t2" || exit 1
python "$OUT/needle_debug.py" --port $PORT --tag t2-fresh --out "$OUT/needle-t2-fresh.json" | tee "$LOGS/fu-t2-needle-fresh.log" | sed 's/^/  /' | tee -a "$SUM"
lab > "$LOGS/fu-t2-lab.log" 2>&1
python "$OUT/needle_debug.py" --port $PORT --tag t2-after-lab --out "$OUT/needle-t2-after-lab.json" | sed 's/^/  /' | tee -a "$SUM"
python - <<'PY'
import json
p = "benchmarks/quality/Qwen4-35B-A3B-loop-t2.json"
d = json.load(open(p)); d.pop("needle", None); json.dump(d, open(p, "w"), indent=2)
PY
python scripts/eval/eval_and_chart.py --run --port $PORT --workers 1 --mmlu-samples 100 --humaneval-samples 20 \
    --labbench-samples 25 --needle-lengths 1024,4096,16384 --no-thinking --tag Qwen4-35B-A3B-loop-t2 > "$LOGS/fu-t2-quality.log" 2>&1
echo "  t2 quality needle rerun: $(grep -A3 '^Needle' "$LOGS/fu-t2-quality.log" | tr -s ' ' | tr '\n' ' ')" | tee -a "$SUM"
serve_arm qwen4 "$LOGS/fu-t3-serve.log" DSPARK_DRAFT= QWEN4_LOOP="$BUNDLES/default_t3" || exit 1
python scripts/eval/eval_and_chart.py --run --port $PORT --workers 1 --mmlu-samples 100 --humaneval-samples 20 \
    --labbench-samples 25 --needle-lengths 1024,4096,16384 --no-thinking --tag Qwen4-35B-A3B-loop-t3 > "$LOGS/fu-t3-quality.log" 2>&1
echo "  t3 quality rerun: $(grep -E 'Overall' "$LOGS/fu-t3-quality.log" | tr -d ' ')" | tee -a "$SUM"
python "$OUT/needle_debug.py" --port $PORT --tag t3 --out "$OUT/needle-t3.json" | sed 's/^/  /' | tee -a "$SUM"
serve_arm qwen4 "$LOGS/fu-plain-serve.log" DSPARK_DRAFT= || exit 1
python "$OUT/needle_debug.py" --port $PORT --tag plain --out "$OUT/needle-plain.json" | sed 's/^/  /' | tee -a "$SUM"
echo "  tracebacks: $(cat "$LOGS"/fu-*-serve.log | grep -c Traceback)" | tee -a "$SUM"
serve_stop
echo "FOLLOWUP-DONE $(date +%H:%M)" | tee -a "$SUM"
