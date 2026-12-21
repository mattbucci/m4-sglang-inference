#!/bin/bash
# Draft profiles of the qwen4 preset for policy work: at every position of a request, how many of three
# drafts a forward there would have kept (SGLANG_MLX_LOOKUP_PROFILE with a fixed count of three; the
# forward keeps none, so the next one starts a token on). scripts/bench/draft_policy_sim.py --trace
# replays a policy on these requests exactly.
#   turns   omp agent turns, 256 tokens: one a session with thinking on (26) and 13 with thinking off,
#           each three times the way omp sends them (no sampling fields: temperature 1.0) and once greedy
#   ab      decode_ab's six depths, greedy (one run) and temperature 1.0 (three runs)
# The head picks its drafts as change 101 does (token ids below 32,768, the added tokens, the request's own).
# Decode is slow in this mode (a four-row forward a token); nothing here is a timing.
#   bash profile.sh   (OOM guard running; detached)
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
B=$REPO/benchmarks/perf/2026-12-21/qwen4-policy-traces
R=evals/swebench/runs
M=$(ls -d $HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/*/ | head -1)
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-101
source scripts/bench/serve_arm.sh
pgrep -f oom_guard.sh >/dev/null || { echo "OOM guard not running"; exit 1; }
DEEP=(CTX=262208 MEM_FRAC=0.5 CHUNKED=1024)
FIXED=(SGLANG_MLX_DSPARK_ADAPTIVE=0 SGLANG_MLX_DSPARK_DRAFTS=3 SGLANG_MLX_MTP_PICK_ROWS=${PICK_ROWS:-32768})
SAMPLED='{"temperature": 1.0, "top_p": 0.95, "top_k": 20}'
echo "queued $(date '+%m-%d %H:%M')"
replay() {   # replay <on|off> <greedy|defaults> <repeats>
    local run=qwen4-thinking-omp-26inst-2026-12-16 limit=0 out=turns-$2-$1
    [ $1 = off ] && { run=qwen4-omp-allenvs-26inst-2026-12-15; limit=13; }
    python scripts/bench/mtp_head_replay.py --runs $R/$run --thinking $1 --per-session 1 --limit $limit \
        --max-tokens 256 --sampling $2 --repeats $3 --log $B/logs/turns-serve.log --arm $out \
        --out $B/$out.json > $B/$out.out 2>&1
    echo "  $out: rc=$? $(tail -1 $B/$out.out | cut -c1-140)"
}
for part in ${PARTS:-turns ab}; do
    : > $B/profile-$part.jsonl
    echo "--- $part $(date +%H:%M)"
    serve_arm qwen4 $B/logs/$part-serve.log "${DEEP[@]}" "${FIXED[@]}" SGLANG_MLX_LOOKUP_PROFILE=$B/profile-$part.jsonl > /dev/null \
        || { echo "  $part: boot failed"; continue; }
    echo "  $(grep -v server_args $B/logs/$part-serve.log | grep -o 'MLX lookup profile.*' | cut -c1-120)"
    if [ $part = turns ]; then
        replay on defaults 3; replay off defaults 3; replay on greedy 1; replay off greedy 1
    else
        python scripts/bench/decode_ab.py --port 23334 --tag ab-greedy --tokenizer $M --contexts 512,4096,8192,32768,65536,131072 \
            --runs 1 --max-tokens 256 --out $B/ab-greedy.json > $B/ab-greedy.out 2>&1
        echo "  ab greedy: rc=$?"
        python scripts/bench/decode_ab.py --port 23334 --tag ab-sampled --tokenizer $M --contexts 512,4096,8192,32768,65536,131072 \
            --runs 3 --max-tokens 256 --extra-body "$SAMPLED" --out $B/ab-sampled.json > $B/ab-sampled.out 2>&1
        echo "  ab sampled: rc=$?"
    fi
    echo "  tracebacks: $(grep -v server_args $B/logs/$part-serve.log | grep -c Traceback); records $(wc -l < $B/profile-$part.jsonl)"
    serve_stop
done
echo "PROFILE-DONE $(date '+%m-%d %H:%M')"
