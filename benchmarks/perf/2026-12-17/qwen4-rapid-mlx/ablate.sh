#!/bin/bash
# Issue #67, second part: which of Rapid-MLX's default Qwen4 decode paths carry its lead over the qwen4
# preset. The same decode_ab.py protocol as ab.sh, one Rapid-MLX arm per path switched off with its own
# variable, then all four off, then the defaults again for drift:
#   rapid-on       defaults (fused GDN decode, affine4 MoE, fused hyper-connections, fused QSA decode)
#   no-gdn         RAPID_MLX_QWEN4_FUSED_GDN_DECODE=0
#   no-affine4     RAPID_MLX_QWEN35_AFFINE4=0
#   no-hc          RAPID_MLX_QWEN4_FUSED_HC=0
#   no-qsa         RAPID_MLX_QWEN4_FUSED_QSA_DECODE=0
#   all-off        all four
#   rapid-on-again
# Starts after the PID given as $1 exits and brings production back at the end.   bash ablate.sh <pid>
set -u
cd "$(dirname "$0")/../../../.." && REPO=$PWD
WAIT_PID=${1:-0}
while [ "$WAIT_PID" != 0 ] && kill -0 "$WAIT_PID" 2>/dev/null; do sleep 30; done
B=$REPO/benchmarks/perf/2026-12-17/qwen4-rapid-mlx/ablate
V=$HOME/.cache/m4-sglang/rapid-mlx-venv
M=$HOME/.cache/huggingface/hub/models--mlx-community--Qwen4-35B-A3B-4bit/snapshots/8f55c0174eea7d6ee46ccaefdc1b59b219800209
mkdir -p "$B"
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
rapid() {   # tag, extra environment
    local tag=$1; shift
    echo "--- $tag $(date '+%m-%d %H:%M') $*"
    stop_server
    env RAPID_MLX_TELEMETRY=0 DO_NOT_TRACK=1 RAPID_MLX_DISABLE_VERSION_CHECK=1 HF_HUB_OFFLINE=1 "$@" \
        nohup $V/bin/rapid-mlx serve $M --host 127.0.0.1 --port 23336 --yes --disable-model-downloads \
        --max-num-seqs 1 > $B/$tag.server.log 2>&1 &
    if ! wait_up 23336 900; then echo "  $tag: server did not come up"; tail -20 $B/$tag.server.log; return 1; fi
    grep -o -E "\[(qwen4_gdn|qwen35_affine4|gdn_fusion|moe_fusion|qwen35_router)\][^/]{0,80}" $B/$tag.server.log | sort -u | sed 's/^/  /'
    quiet_begin
    echo "  $(quiet_state)"
    python scripts/bench/decode_ab.py --port 23336 --tag $tag --tokenizer $M --contexts $CTXS --runs 3 \
        --max-tokens 256 --out $B/$tag.json > $B/$tag.out 2>&1
    echo "  $tag: rc=$? $(grep -E '^\[' $B/$tag.out | tr '\n' ' ' | cut -c1-400)"
    quiet_end
}
echo "ablate started $(date '+%m-%d %H:%M')"
rapid rapid-on
rapid no-gdn RAPID_MLX_QWEN4_FUSED_GDN_DECODE=0
rapid no-affine4 RAPID_MLX_QWEN35_AFFINE4=0
rapid no-hc RAPID_MLX_QWEN4_FUSED_HC=0
rapid no-qsa RAPID_MLX_QWEN4_FUSED_QSA_DECODE=0
rapid all-off RAPID_MLX_QWEN4_FUSED_GDN_DECODE=0 RAPID_MLX_QWEN35_AFFINE4=0 RAPID_MLX_QWEN4_FUSED_HC=0 RAPID_MLX_QWEN4_FUSED_QSA_DECODE=0
rapid rapid-on-again
python scripts/bench/decode_ab.py --compare $B/rapid-on.json $B/no-gdn.json $B/no-affine4.json $B/no-hc.json $B/no-qsa.json \
    $B/all-off.json $B/rapid-on-again.json > $B/compare.md 2>&1
cat $B/compare.md
echo "ABLATE-DONE $(date '+%m-%d %H:%M')"

stop_server
nohup bash scripts/launch.sh qwen4 > logs/production-qwen4.log 2>&1 &
if wait_up 23334 900; then echo "PRODUCTION-UP=yes $(date '+%m-%d %H:%M')"; else echo "PRODUCTION-UP=no $(date '+%m-%d %H:%M')"; fi
