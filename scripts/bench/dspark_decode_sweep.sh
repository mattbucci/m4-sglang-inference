#!/usr/bin/env bash
# Decode tok/s of the inkling2 preset with and without the DSpark draft, per
# draft count (spec 13). One server per arm; greedy 256-token replies to fixed
# prompts; decode time excludes the first token.
#
#   DRAFT_DIR=<dir with mtp.safetensors + config.json> bash scripts/bench/dspark_decode_sweep.sh [arms...]
#   arms: plain or a draft count (default: plain 3 5 7)
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${OUT:-$REPO/benchmarks/dspark}"
mkdir -p "$OUT"
ARMS=("$@"); [ ${#ARMS[@]} -eq 0 ] && ARMS=(plain 3 5 7)
: "${DRAFT_DIR:?set DRAFT_DIR}"
stop() { local p; p=$(pgrep -f "sglang.launch_server" | head -1); [ -n "$p" ] && kill "$p"; for _ in $(seq 1 24); do pgrep -f "sglang.launch_server" >/dev/null || return 0; sleep 5; done; }
for arm in "${ARMS[@]}"; do
    stop
    if [ "$arm" = plain ]; then
        nohup bash "$REPO/scripts/launch.sh" inkling2 > "$OUT/serve-$arm.log" 2>&1 &
    else
        SGLANG_MLX_DSPARK_DRAFT="$DRAFT_DIR" SGLANG_MLX_DSPARK_DRAFTS="$arm" \
            nohup bash "$REPO/scripts/launch.sh" inkling2 > "$OUT/serve-$arm.log" 2>&1 &
    fi
    sleep 20
    for _ in $(seq 1 90); do curl -s -m 3 localhost:23334/health >/dev/null && break; sleep 4; done
    python3 - "$arm" "$OUT/decode-$arm.json" <<'PYEOF'
import json, sys, time, urllib.request
arm, out = sys.argv[1], sys.argv[2]
prompts = [
    "Write a Python class for an LRU cache with get and put, with docstrings and a short usage example.",
    "Explain how a hash map handles collisions, with two strategies compared in detail.",
    "Write a bash script that backs up a directory to a dated tarball and keeps the newest seven.",
]
rows = []
for p in prompts:
    body = {"model": "inkling2", "messages": [{"role": "user", "content": p}], "temperature": 0,
            "max_tokens": 256, "ignore_eos": True, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.time(); first = None; usage = None
    req = urllib.request.Request("http://127.0.0.1:23334/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        for line in r:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            d = json.loads(line[6:])
            ch = (d.get("choices") or [{}])[0].get("delta") or {}
            if first is None and (ch.get("content") or ch.get("reasoning_content")):
                first = time.time()
            if d.get("usage"):
                usage = d["usage"]
    end = time.time()
    n = usage["completion_tokens"]
    rows.append({"prompt_tokens": usage["prompt_tokens"], "completion_tokens": n,
                 "ttft_s": round(first - t0, 2), "decode_tok_s": round((n - 1) / (end - first), 2)})
    print(arm, rows[-1], flush=True)
mean = sum(r["decode_tok_s"] for r in rows) / len(rows)
json.dump({"arm": arm, "rows": rows, "mean_decode_tok_s": round(mean, 2)}, open(out, "w"), indent=1)
print(f"{arm}: mean decode {mean:.1f} tok/s", flush=True)
PYEOF
    grep "lookup decode, request" "$OUT/serve-$arm.log" | sed 's/.*request [0-9a-f]*: /  /' || true
done
stop
