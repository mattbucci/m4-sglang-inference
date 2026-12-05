#!/bin/bash
# The qwen4 preset with its MTP head on (the default): every served gate, greedy text against the
# plain preset on the draft_mix prompts, and decode at 1K and 27.5K with and without the head.
#   bash gates.sh <arm.sh>
set -u
source "$1"
export PORT=23340
cd "$(dirname "$0")/../../../.." && REPO=$PWD
OUT=$REPO/benchmarks/perf/2026-12-05/qwen4-mtp; LOGS=$OUT/logs; mkdir -p "$LOGS"
SUM=$OUT/gates.txt
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
V='^VERDICT:|^THINKING (VERIFIED|DEGRADED)|passed in|TOOL EDIT|^PASS|^FAIL|code_words_ok'
texts() {  # texts <tag>: greedy 200-token texts of the draft_mix prompts
    python - "$1" <<'EOF'
import json, sys, urllib.request
sys.path.insert(0, "scripts/bench")
from draft_mix_decode import PROMPTS
out = {}
for kind, prompts in PROMPTS.items():
    for i, p in enumerate(prompts):
        body = {"model": "qwen4", "messages": [{"role": "user", "content": p}], "max_tokens": 200,
                "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
        r = json.load(urllib.request.urlopen(urllib.request.Request("http://localhost:23340/v1/chat/completions",
            json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=600))
        out[f"{kind}{i}"] = r["choices"][0]["message"]["content"]
json.dump(out, open(f"benchmarks/perf/2026-12-05/qwen4-mtp/texts-{sys.argv[1]}.json", "w"), indent=1)
EOF
}
echo "# $(date '+%Y-%m-%d %H:%M') qwen4 preset, MTP head on" | tee -a "$SUM"
serve_arm qwen4 "$LOGS/gates-serve.log" || exit 1
grep -h "MTP head enabled\|adaptive draft count\|Qwen4 vision" "$LOGS/gates-serve.log" | cut -c1-170 | tee -a "$SUM"
for p in validate thinking codegen defaults sessions vision video tool_edit penalties; do
    s=probe_$p.py; [ $p = validate ] && s=validate_capabilities.py
    extra=""; [ $p = tool_edit ] && extra="--n 6"
    # shellcheck disable=SC2086
    python scripts/eval/$s --port $PORT $extra > "$LOGS/gate-$p.log" 2>&1
    printf '  %-12s rc=%d  %s\n' "$p" "$?" "$(grep -E "$V" "$LOGS/gate-$p.log" | tail -1 | cut -c1-120)" | tee -a "$SUM"
done
python benchmarks/perf/2026-12-05/qwen4-vision/image_prefix_check.py --port $PORT --log "$LOGS/gates-serve.log" \
    > "$LOGS/gate-image-prefix.log" 2>&1
echo "  image prefix $(tail -1 "$LOGS/gate-image-prefix.log")" | tee -a "$SUM"
python scripts/eval/probe_interleaved_sessions.py --port $PORT --sessions 3 --tokens 3000 --turns 3 \
    --out "$OUT/interleaved.json" > "$LOGS/gate-interleaved.log" 2>&1
echo "  interleaved $(grep -E 'ttft_mean|ttft_max|code_words' "$LOGS/gate-interleaved.log" | tr -d '\n ')" | tee -a "$SUM"
texts head
python scripts/bench/dspark_depth_decode.py --port $PORT --depths 1024,27500 --tag head --out "$OUT/depth-head.json" \
    > "$LOGS/depth-head.log" 2>&1
echo "  depth head: $(tail -3 "$LOGS/depth-head.log" | tr '\n' ' ')" | tee -a "$SUM"
echo "  tracebacks: $(grep -c Traceback "$LOGS/gates-serve.log")" | tee -a "$SUM"
serve_arm qwen4 "$LOGS/plain-serve.log" DSPARK_DRAFT= || exit 1
texts plain
python scripts/bench/dspark_depth_decode.py --port $PORT --depths 1024,27500 --tag plain --out "$OUT/depth-plain.json" \
    > "$LOGS/depth-plain.log" 2>&1
echo "  depth plain: $(tail -3 "$LOGS/depth-plain.log" | tr '\n' ' ')" | tee -a "$SUM"
serve_stop
python - <<'EOF' | tee -a "$SUM"
import json
a = json.load(open("benchmarks/perf/2026-12-05/qwen4-mtp/texts-head.json"))
b = json.load(open("benchmarks/perf/2026-12-05/qwen4-mtp/texts-plain.json"))
for k in a:
    x, y = a[k], b[k]
    n = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), min(len(x), len(y)))
    print(f"  greedy {k}: {'identical' if x == y else f'parts at char {n} of {len(y)}'}")
EOF
echo "GATES-DONE $(date +%H:%M)" | tee -a "$SUM"
