#!/bin/bash
# Keeps the production preset serving. Every INTERVAL seconds: if nothing answers /health on PORT, no SGLang
# server is running, and the kernel reports at least NEED_GB available, start `scripts/launch.sh <preset>`
# with this script's environment (CTX=, MEM_FRAC=, CHUNKED= ... pass through).
#
# The OOM guard (scripts/common/oom_guard.sh) kills the server when available memory drops under 8 GB,
# whatever on the machine took it; without this the gateway then has no backend until someone notices. The
# NEED_GB floor keeps a restart from loading 32 GB of weights into the pressure that caused the kill, and a
# benchmark's own server (any sglang.launch_server process) is never replaced.
#
#   CTX=188000 MEM_FRAC=0.5 CHUNKED=1024 nohup bash scripts/production_keepalive.sh qwen4 > /dev/null 2>&1 &
#   pkill -f production_keepalive.sh     stop it (before taking production down for a test)
# Log: logs/production-keepalive.log; the server's own log is logs/production-<preset>.log.
set -u
PRESET="${1:?usage: production_keepalive.sh <preset>}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${PORT:-23334}"; INTERVAL="${KEEPALIVE_INTERVAL:-30}"; NEED_GB="${KEEPALIVE_NEED_GB:-48}"
LOG="$REPO/logs/production-keepalive.log"
# Anchored at the start of the command line: a shell whose command text merely names the server must not count.
SERVER='^[^ ]*python[0-9.]* -m sglang\.launch_server'
mkdir -p "$REPO/logs"
say() { echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" >> "$LOG"; }
avail_gb() { echo $(( $(sysctl -n kern.memorystatus_level) * $(sysctl -n hw.memsize) / 107374182400 )); }
say "keepalive started for $PRESET (need ${NEED_GB} GB available, every ${INTERVAL} s, pid $$)"
waiting=""
while true; do
    if ! curl -sf -m 10 -o /dev/null "http://127.0.0.1:$PORT/health" && ! pgrep -f "$SERVER" > /dev/null; then
        a=$(avail_gb)
        if [ "$a" -ge "$NEED_GB" ]; then
            say "no server on $PORT, ${a} GB available: starting $PRESET"
            [ -f "$REPO/logs/production-$PRESET.log" ] && cp "$REPO/logs/production-$PRESET.log" "$REPO/logs/production-$PRESET.prev.log"
            (cd "$REPO" && nohup bash scripts/launch.sh "$PRESET" > "logs/production-$PRESET.log" 2>&1 < /dev/null &)
            n=0; until curl -sf -m 5 -o /dev/null "http://127.0.0.1:$PORT/health" || [ $n -ge 600 ]; do sleep 5; n=$((n + 5)); done
            say "health $(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health") after ${n} s"
            waiting=""
        elif [ -z "$waiting" ]; then
            say "no server on $PORT, but only ${a} GB available: waiting for ${NEED_GB}"
            waiting=1
        fi
    fi
    sleep "$INTERVAL"
done
