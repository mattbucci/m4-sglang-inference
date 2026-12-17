#!/bin/bash
# Issue #67: Rapid-MLX 1.1.9 against the qwen4 preset on the same weights (mlx-community/Qwen4-35B-A3B-4bit),
# decode_ab.py at 512 / 4K / 8K / 32K, greedy, 256 tokens, three runs a depth. Arms, in order:
#   rapid (its defaults), rapid-optin (fused GDN decode and fast RMSNorm on too), sglang-plain (preset,
#   no draft), sglang-mtp (the production preset, MTP head), rapid-again (drift check).
# Starts after night14 (PID given as $1) and brings production back at the end.
set -u
REPO=/Users/letsrtfm/AI/m4-sglang-inference; cd $REPO
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
B=benchmarks/perf/2026-12-17/qwen4-rapid-mlx
V=$HOME/.cache/m4-sglang/rapid-mlx-venv
M=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/8f55c0174eea7d6ee46ccaefdc1b59b219800209
mkdir -p $B
source ~/miniforge3/etc/profile.d/conda.sh; conda activate sglang-100
source scripts/bench/quiet_gpu.sh
CTXS=512,4096,8192,32768
stop_server() {
    pkill -KILL -f "sglang.launch_server" 2>/dev/null
    pkill -KILL -f "sglang::scheduler" 2>/dev/null
    pkill -KILL -f "sglang::detokenizer" 2>/dev/null
    pkill -KILL -f "rapid-mlx serve" 2>/dev/null
    sleep 5
}
wait_up() {   # port, seconds
    local n=0
    while [ $n -lt $2 ]; do
        curl -sf -m 5 http://127.0.0.1:$1/v1/models > /dev/null 2>&1 && return 0
        sleep 5; n=$((n + 5))
    done
    return 1
}
bench() {   # tag, port
    quiet_begin
    echo "  $(quiet_state)"
    python scripts/bench/decode_ab.py --port $2 --tag $1 --tokenizer $M --contexts $CTXS --runs 3 \
        --max-tokens 256 --out $B/$1.json > $B/$1.out 2>&1
    echo "  $1: rc=$? $(tail -3 $B/$1.out | tr '\n' ' ' | cut -c1-300)"
    quiet_end
}
rapid() {   # tag, extra environment
    local tag=$1; shift
    echo "--- $tag $(date '+%m-%d %H:%M')"
    stop_server
    env RAPID_MLX_TELEMETRY=0 DO_NOT_TRACK=1 RAPID_MLX_DISABLE_VERSION_CHECK=1 HF_HUB_OFFLINE=1 "$@" \
        nohup $V/bin/rapid-mlx serve $M --host 127.0.0.1 --port 23336 --yes --disable-model-downloads \
        --max-num-seqs 1 > $B/$tag.server.log 2>&1 &
    if ! wait_up 23336 900; then echo "  $tag: server did not come up"; tail -20 $B/$tag.server.log; return 1; fi
    bench $tag 23336
}
sgl() {   # tag, extra environment
    local tag=$1; shift
    echo "--- $tag $(date '+%m-%d %H:%M')"
    stop_server
    env CTX=40960 "$@" nohup bash scripts/launch.sh qwen4 > $B/$tag.server.log 2>&1 &
    if ! wait_up 23334 900; then echo "  $tag: server did not come up"; return 1; fi
    grep -v server_args $B/$tag.server.log | grep -m1 "MTP head enabled" | cut -c1-160
    bench $tag 23334
}
echo "night15 started $(date '+%m-%d %H:%M')"
# The OOM guards already running (scripts/common/oom_guard.sh) cover the 32K depth.

rapid rapid
rapid rapid-optin RAPID_MLX_QWEN4_FUSED_GDN_DECODE=1 RAPID_MLX_QWEN4_FAST_RMSNORM=1
sgl sglang-plain DSPARK_DRAFT=
sgl sglang-mtp
rapid rapid-again
python scripts/bench/decode_ab.py --compare $B/rapid.json $B/rapid-optin.json $B/sglang-plain.json $B/sglang-mtp.json $B/rapid-again.json > $B/compare.md 2>&1
cat $B/compare.md
echo "RAPID-AB-DONE $(date '+%m-%d %H:%M')"

stop_server
nohup bash scripts/launch.sh qwen4 > logs/production-qwen4.log 2>&1 &
if wait_up 23334 900; then echo "PRODUCTION-UP=yes $(date '+%m-%d %H:%M')"; else echo "PRODUCTION-UP=no $(date '+%m-%d %H:%M')"; fi
