#!/bin/bash
# After patch 018 counts the slots a request takes: the sessions probe and a slot-exhaustion stress
# (distinct prompts, three times the auxiliary-slot count, at the preset's concurrency) per radix preset.
#   bash slots_check.sh <arm.sh> [preset ...]
set -u
source "$1"; shift
export PORT="${PORT:-23340}"
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-04/v1.0.0-rebase; LOGS=$OUT/logs; mkdir -p "$LOGS"
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
PRESETS=("$@"); [ ${#PRESETS[@]} -gt 0 ] || PRESETS=(gemma4-31b gemma4 qwen36 qwen36-27b nemotron-30b flint)
for preset in "${PRESETS[@]}"; do
    serve_arm "$preset" "$LOGS/slots-$preset-serve.log" || { echo "$preset: BOOT FAILED" | tee -a "$OUT/slots.txt"; continue; }
    python scripts/eval/probe_sessions.py --port "$PORT" > "$LOGS/slots-$preset-sessions.log" 2>&1
    sessions=$(grep "^VERDICT" "$LOGS/slots-$preset-sessions.log" | tail -1)
    slots=$(grep -o "[0-9]* auxiliary-state slots" "$LOGS/slots-$preset-serve.log" | head -1 | cut -d' ' -f1)
    conc=$(grep -o "'max_running_requests': [0-9]*" "$LOGS/slots-$preset-serve.log" | head -1 | grep -o "[0-9]*$")
    python - "$PORT" "${slots:-16}" "${conc:-4}" > "$LOGS/slots-$preset-stress.log" 2>&1 <<'PY'
import concurrent.futures as cf, json, sys, urllib.request
port, slots, conc = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
n = 3 * slots
def ask(i):
    body = {"model": "default", "max_tokens": 16, "temperature": 0,
            "messages": [{"role": "user", "content": f"Request {i}: name a colour and the number {i * 7919 % 1000}."}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(f"http://localhost:{port}/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r)["choices"][0]["finish_reason"]
with cf.ThreadPoolExecutor(conc) as ex:
    reasons = list(ex.map(ask, range(n)))
print(f"{n} requests at concurrency {conc} on {slots} slots: {reasons.count('length') + reasons.count('stop')} finished")
PY
    stress=$(tail -1 "$LOGS/slots-$preset-stress.log")
    errs=$(grep -c "Not enough MLX auxiliary\|Traceback" "$LOGS/slots-$preset-serve.log")
    printf "%-14s %s | %s | server errors %s\n" "$preset" "$sessions" "$stress" "$errs" | tee -a "$OUT/slots.txt"
    serve_stop
done
echo SLOTS-DONE
