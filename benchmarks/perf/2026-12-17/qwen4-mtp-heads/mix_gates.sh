#!/bin/bash
# Issue #66: the qwen4 preset with the release's Dec 7 MTP head (its default after the head swap) against
# the Dec 5 head on draft_mix_decode.py (three prose and three code prompts, 200 tokens, greedy and the
# checkpoint's sampling), in the order 1205, 1207, 1205, 1207, display asleep; then every served gate and the
# quality eval on the preset as shipped, which it leaves serving.   bash mix_gates.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-17/qwen4-mtp-heads; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/mix_gates.txt
HEADS=$HOME/AI/models/mtp-drafts
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
PORT=23334
echo "# $(date '+%Y-%m-%d %H:%M') qwen4 preset, Dec 5 against Dec 7 MTP head" | tee "$SUM"
n=0
for head in 1205 1207 1205 1207; do
    n=$((n + 1)); tag="mix$n-$head"
    if [ $head = 1205 ]; then envs="DSPARK_DRAFT=$HEADS/Qwen4-35B-A3B-mtp-1205"; else envs="DSPARK_DRAFT=$HEADS/Qwen4-35B-A3B-mtp"; fi
    # shellcheck disable=SC2086
    serve_arm qwen4 "$LOGS/$tag-serve.log" $envs > /dev/null || { echo "$tag: BOOT FAILED" | tee -a "$SUM"; continue; }
    grep -v server_args "$LOGS/$tag-serve.log" | grep -m1 "MTP head enabled" | sed 's/^\[[^]]*\] //' | cut -c1-120 | sed 's/^/  /' | tee -a "$SUM"
    quiet_begin
    python scripts/bench/draft_mix_decode.py --port $PORT --tag "$tag" --out "$OUT/$tag.json" > "$LOGS/$tag.log" 2>&1
    rc=$?
    quiet_end
    echo "== $tag rc=$rc" | tee -a "$SUM"; tail -6 "$LOGS/$tag.log" | tee -a "$SUM"
    echo "  tracebacks: $(grep -v server_args "$LOGS/$tag-serve.log" | grep -c Traceback)" | tee -a "$SUM"
done

V='^VERDICT:|^THINKING (VERIFIED|DEGRADED)|passed in|^--- .*passed|DEFAULT SAMPLING|RESULT|code_words_ok'
run() {
    local name=$1; shift
    local t0=$SECONDS
    "$@" > "$LOGS/gate-$name.log" 2>&1
    local rc=$?
    printf '  %-14s rc=%d %4ds  %s\n' "$name" "$rc" $((SECONDS - t0)) \
        "$(grep -E "$V" "$LOGS/gate-$name.log" | tail -1 | cut -c1-140)" | tee -a "$SUM"
}
echo "# $(date '+%Y-%m-%d %H:%M') qwen4 preset defaults (Dec 7 head): gates" | tee -a "$SUM"
serve_arm qwen4 "$LOGS/gates-serve.log" > /dev/null || { echo "BOOT FAILED" | tee -a "$SUM"; exit 1; }
grep -v server_args "$LOGS/gates-serve.log" | grep "fused Qwen4\|fused MoE router\|grouped decode linears\|MTP head enabled\|MTP adaptive" \
    | sed 's/^\[[^]]*\] //' | sort -u | cut -c1-150 | sed 's/^/  /' | tee -a "$SUM"
run validate python scripts/eval/validate_capabilities.py --port $PORT
for p in thinking codegen defaults sessions vision; do run "$p" python scripts/eval/probe_$p.py --port $PORT; done
run tool_edit python scripts/eval/probe_tool_edit.py --port $PORT --n 6 --out "$OUT/tool-edit.json"
run penalties python scripts/eval/probe_penalties.py --port $PORT --out "$OUT/penalties.json"
run interleaved python scripts/eval/probe_interleaved_sessions.py --port $PORT --sessions 3 --tokens 8000 --turns 3 \
    --out "$OUT/interleaved.json"
run quality python scripts/eval/eval_and_chart.py --run --port $PORT --workers 1 --mmlu-samples 100 \
    --humaneval-samples 20 --labbench-samples 25 --needle-lengths 1024,4096,16384 --no-thinking --tag "Qwen4-35B-A3B-mtp1207"
python - <<'PY' | tee -a "$SUM"
import json
for tag in ("Qwen4-35B-A3B-fold", "Qwen4-35B-A3B-mtp1207"):
    r = json.load(open(f"benchmarks/quality/{tag}.json"))
    l = r["labbench"]["_overall"]
    print(f"  {tag}: MMLU {r['mmlu']['correct']}/{r['mmlu']['total']}  HumanEval {r['humaneval']['passed']}/{r['humaneval']['total']}  "
          f"LAB-Bench {l['correct']}/{l['total']}  needle {[x['found'] for x in r['needle']['results']]}")
PY
echo "  tracebacks: $(grep -v server_args "$LOGS/gates-serve.log" | grep -c Traceback)" | tee -a "$SUM"
echo "GATES-DONE $(date +%H:%M)" | tee -a "$SUM"
