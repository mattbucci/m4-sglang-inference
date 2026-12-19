#!/bin/bash
# Patch 091 on (SGLANG_MLX_QWEN4_QSA_KERNELS=1) with the qwen4 preset: the six-prompt mix and every served gate on the preset as shipped,
# which it leaves serving as production. No quality eval: decode is bit-identical (fidelity.txt).   bash gates.sh
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
source scripts/bench/serve_arm.sh
source scripts/bench/quiet_gpu.sh
OUT=$REPO/benchmarks/perf/2026-12-19/qwen4-qsa-decode; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/gates.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
PORT=23334
V='^VERDICT:|^THINKING (VERIFIED|DEGRADED)|passed in|^--- .*passed|DEFAULT SAMPLING|RESULT|code_words_ok'
run() {
    local name=$1; shift
    local t0=$SECONDS
    "$@" > "$LOGS/gate-$name.log" 2>&1
    local rc=$?
    printf '  %-14s rc=%d %4ds  %s\n' "$name" "$rc" $((SECONDS - t0)) \
        "$(grep -E "$V" "$LOGS/gate-$name.log" | tail -1 | cut -c1-140)" | tee -a "$SUM"
}
echo "# $(date '+%Y-%m-%d %H:%M') qwen4 preset with patch 091: mix, gates" | tee "$SUM"
serve_arm qwen4 "$LOGS/gates-serve.log" SGLANG_MLX_QWEN4_QSA_KERNELS=1 > /dev/null || { echo "BOOT FAILED" | tee -a "$SUM"; exit 1; }
grep -v server_args "$LOGS/gates-serve.log" | grep "fused Qwen4\|sparse-attention decode kernels\|MoE decode kernels\|GatedDeltaNet decode kernel\|fused MoE router\|grouped decode linears\|MTP head enabled\|MTP adaptive" \
    | sed 's/^\[[^]]*\] //' | sort -u | cut -c1-230 | sed 's/^/  /' | tee -a "$SUM"
quiet_begin
python scripts/bench/draft_mix_decode.py --port $PORT --tag mix-091 --out "$OUT/mix-091.json" > "$LOGS/mix-091.log" 2>&1
echo "== mix rc=$?" | tee -a "$SUM"; tail -4 "$LOGS/mix-091.log" | tee -a "$SUM"
quiet_end
run validate python scripts/eval/validate_capabilities.py --port $PORT
for p in thinking codegen defaults sessions vision; do run "$p" python scripts/eval/probe_$p.py --port $PORT; done
run tool_edit python scripts/eval/probe_tool_edit.py --port $PORT --n 6 --out "$OUT/tool-edit.json"
run penalties python scripts/eval/probe_penalties.py --port $PORT --out "$OUT/penalties.json"
run interleaved python scripts/eval/probe_interleaved_sessions.py --port $PORT --sessions 3 --tokens 8000 --turns 3 \
    --out "$OUT/interleaved.json"
echo "  failures: $(grep -v server_args "$LOGS/gates-serve.log" | grep -c 'kernel failed\|kernels failed'), tracebacks: $(grep -v server_args "$LOGS/gates-serve.log" | grep -c Traceback)" | tee -a "$SUM"
echo "GATES-DONE $(date +%H:%M)" | tee -a "$SUM"
