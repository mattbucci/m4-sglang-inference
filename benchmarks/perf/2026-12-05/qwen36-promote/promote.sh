#!/bin/bash
# qwen36 on SGLang v1.0.0 before it goes back on the gateway: every served check the production
# preset carries, one server at a time, receipts here.
#   A  production preset (CTX 32768, MAX_RUNNING 8, radix on), port 23340: basic gates, tool edit,
#      penalties, positions under concurrency, thinking under load, interleaved sessions, hit
#      determinism, follow-up fidelity, finish-state resume, batched streams, loops, quality evals
#   B  decode at depth (70K / 140K targets) on the 256K recipe with a 131K pool
#   C  depth recall at the 215,040 label (245K realized) on the 256K recipe
#   D  SWE-bench Lite, the 26 instances of ../../../../evals/swebench/runs/qwen36-omp-final-26inst-2026-11-12
#      (smoke.sh serves on 23334 itself)
#   bash promote.sh <arm.sh> [phase ...]      phases default to A B C D
set -u
source "$1"; shift
PHASES=("$@"); [ ${#PHASES[@]} -gt 0 ] || PHASES=(A B C D)
export PORT=23340
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen36-promote; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/summary.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
TOK=$(ls -d ~/.cache/huggingface/hub/models--mlx-community--Qwen3.6-35B-A3B-4bit/snapshots/*/ | head -1)
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }

say() { echo "$*" | tee -a "$SUM"; }
run() {  # run <name> <verdict-regex> <cmd...>
    local name=$1 rx=$2; shift 2
    local t0=$SECONDS
    "$@" > "$LOGS/$name.log" 2>&1
    local rc=$?
    say "$(printf '  %-22s rc=%d %4ds  %s' "$name" "$rc" $((SECONDS - t0)) \
        "$(grep -E "$rx" "$LOGS/$name.log" | tail -1 | cut -c1-140)")"
}
wired_start() { ( while :; do vm_stat | awk '/Pages wired down/ {printf "%.2f\n", $4 * 16384 / 1e9}'; /bin/sleep 2; done ) > "$1" & WIRED=$!; }
wired_stop() { kill $WIRED 2>/dev/null; say "  wired peak $(sort -n "$1" | tail -1) GB"; }
tracebacks() { say "  tracebacks in the server log: $(grep -c Traceback "$1")"; }

phase_A() {
    say "## A production preset $(date +%H:%M)"
    serve_arm qwen36 "$LOGS/A-serve.log" || { say "A: BOOT FAILED"; return; }
    local V='^VERDICT:|^THINKING (VERIFIED|DEGRADED)|passed in|^--- .*passed|DEFAULT SAMPLING'
    run validate "$V" python scripts/eval/validate_capabilities.py --port $PORT
    for p in thinking vision video codegen defaults sessions; do
        run "$p" "$V" python scripts/eval/probe_$p.py --port $PORT
    done
    run tool_edit 'VERDICT|STRONG|PARTIAL|FAIL' python scripts/eval/probe_tool_edit.py --port $PORT --n 6 --out "$OUT/tool-edit.json"
    run penalties 'PASS|FAIL|passed' python scripts/eval/probe_penalties.py --port $PORT --out "$OUT/penalties.json"
    run concurrent_positions 'VERDICT|PASS|FAIL' python scripts/eval/probe_concurrent_positions.py --port $PORT --tag v100
    run thinking_under_load 'VERDICT|PASS|FAIL|solo' python scripts/eval/probe_thinking_under_load.py --port $PORT --tag v100 --out "$OUT/thinking-under-load.json"
    run interleaved 'ratio|VERDICT|code' python scripts/eval/probe_interleaved_sessions.py --port $PORT --sessions 3 --tokens 8000 --turns 3 --out "$OUT/interleaved.json"
    run interleaved_conc 'ratio|VERDICT|code' python scripts/eval/probe_interleaved_sessions.py --port $PORT --sessions 3 --tokens 8000 --turns 3 --concurrent --out "$OUT/interleaved-concurrent.json"
    run hit_determinism 'VERDICT|PASS|FAIL|pass' python scripts/eval/probe_multiturn_hit_determinism.py --port $PORT --out "$OUT/hit-determinism.json"
    run followup 'KL|VERDICT|mean' python scripts/eval/probe_followup_fidelity.py --port $PORT --tokenizer "$TOK" --tag v100 --out "$OUT/followup.json"
    run finish_state 'VERDICT|PASS|FAIL' python scripts/eval/probe_finish_state_resume.py --port $PORT
    run streams 'streams|aggregate' python scripts/bench/concurrent_decode_probe.py --port $PORT --tag qwen36-v100 --out "$OUT/streams.json"
    run loops 'cap|loop|repeat|VERDICT' python scripts/eval/probe_loops.py --port $PORT --tag v100 --out "$OUT/loops.json"
    run quality 'MMLU|HumanEval|needle|Needle' python scripts/eval/eval_and_chart.py --run --port $PORT --workers 1 \
        --mmlu-samples 100 --humaneval-samples 20 --labbench-samples 25 --needle-lengths 1024,4096,16384 \
        --no-thinking --tag "Qwen3.6-35B-A3B-v1.0.0"
    tracebacks "$LOGS/A-serve.log"
    serve_stop
}

phase_B() {
    say "## B decode at depth $(date +%H:%M)"
    serve_arm qwen36 "$LOGS/B-serve.log" CTX=131136 MEM_FRAC=0.5 CHUNKED=1024 EXTRA_ARGS=--disable-radix-cache \
        || { say "B: BOOT FAILED"; return; }
    wired_start "$LOGS/B.wired"
    run depth 'decode' python scripts/bench/published_shape_sweep.py --port $PORT --contexts 70000,140000 \
        --max-tokens 256 --tag q36deep-v100 --out "$OUT/depth.json"
    grep "cold" "$LOGS/depth.log" | tee -a "$SUM"
    wired_stop "$LOGS/B.wired"; tracebacks "$LOGS/B-serve.log"
    serve_stop
}

phase_C() {
    say "## C depth recall at the 215,040 label $(date +%H:%M)"
    serve_arm qwen36 "$LOGS/C-serve.log" CTX=262208 MEM_FRAC=0.5 CHUNKED=1024 MAX_RUNNING=1 \
        EXTRA_ARGS=--disable-radix-cache || { say "C: BOOT FAILED"; return; }
    wired_start "$LOGS/C.wired"
    run recall 'rung|score' python scripts/eval/probe_depth_recall.py --port $PORT --labels 215040 --seed 42 \
        --tag qwen36-v100 --outdir "$OUT"
    wired_stop "$LOGS/C.wired"; tracebacks "$LOGS/C-serve.log"
    serve_stop
}

phase_D() {
    say "## D SWE-bench Lite, 26 instances on omp $(date +%H:%M)"
    local run=evals/swebench/runs/qwen36-omp-v100-26inst-2026-12-05
    local ids; ids=$(python3 -c "
import json
print(' '.join(json.loads(l)['instance_id'] for l in open('evals/swebench/runs/qwen36-omp-final-26inst-2026-11-12/predictions.jsonl')))")
    PORT=23334 serve_stop
    PRESET=qwen36 TIMEOUT=900 MODEL_KEY=qwen36-v100 INSTANCE_IDS="$ids" OUT="$run" \
        bash evals/swebench/smoke.sh > "$LOGS/D-smoke.log" 2>&1
    say "  smoke rc=$? predictions $(wc -l < "$run/predictions.jsonl" 2>/dev/null)"
    PORT=23334 serve_stop
    python evals/swebench/score_local.py --predictions "$run/predictions.jsonl" --out "$run/scores.jsonl" \
        > "$run/score_local.log" 2>&1
    say "  score_local rc=$? resolved $(grep -c '"resolved": true' "$run/scores.jsonl" 2>/dev/null)/26"
}

say "# $(date '+%Y-%m-%d %H:%M') sglang $(python -c 'import sglang;print(sglang.__version__)') phases ${PHASES[*]}"
for ph in "${PHASES[@]}"; do "phase_$ph"; done
say "PROMOTE-DONE $(date +%H:%M)"
