# Source me: serve one preset for a measurement arm.
#
#   serve_arm <preset> <log> [ENV=value ...]   start scripts/launch.sh <preset> detached with the
#                                              given environment and wait for /v1/models
#   serve_stop                                 stop whatever listens on the port, then scheduler orphans
#
# PORT (default 23334) is the port waited on and stopped; pass PORT=<n> to serve_arm as well when it
# is not the default. Servers are stopped by port, never by pattern, so a driver whose own command
# line names a preset is safe. One model per host: serve_arm stops the previous arm first.
_SERVE_ARM_REPO="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")/../.." && pwd)"

serve_stop() {
    local port=${PORT:-23334} pids
    pids=$(lsof -ti tcp:"$port" -sTCP:LISTEN 2>/dev/null)
    [ -n "$pids" ] && kill $pids 2>/dev/null
    for _ in $(seq 1 60); do
        lsof -ti tcp:"$port" -sTCP:LISTEN >/dev/null 2>&1 || break
        sleep 1
    done
    pids=$(lsof -ti tcp:"$port" -sTCP:LISTEN 2>/dev/null)
    [ -n "$pids" ] && kill -9 $pids 2>/dev/null
    pids=$(pgrep -f "sglang::scheduler|sglang::detokenizer" 2>/dev/null | tr '\n' ' ')
    [ -n "$pids" ] && kill -9 $pids 2>/dev/null
    sleep 3
}

serve_arm() {
    local preset=$1 log=$2 port=${PORT:-23334}; shift 2
    serve_stop
    # stdin and every inherited descriptor are detached: a caller that pipes serve_arm's output
    # must not wait on the server.
    (cd "$_SERVE_ARM_REPO" && env "$@" nohup bash scripts/launch.sh "$preset" > "$log" 2>&1 < /dev/null &) > /dev/null 2>&1
    local t0=$SECONDS
    while [ $((SECONDS - t0)) -lt 900 ]; do
        if curl -s -m 2 "localhost:$port/v1/models" > /dev/null 2>&1; then
            echo "serve_arm $preset ready after $((SECONDS - t0)) s"
            return 0
        fi
        if [ $((SECONDS - t0)) -gt 20 ] && ! pgrep -f "launch.sh $preset" > /dev/null 2>&1 \
            && ! lsof -ti tcp:"$port" > /dev/null 2>&1 && grep -q "Traceback\|Error" "$log"; then
            echo "serve_arm $preset FAILED"; grep -v server_args "$log" | tail -30; return 1
        fi
        sleep 3
    done
    echo "serve_arm $preset timed out"; grep -v server_args "$log" | tail -30; return 1
}
