# Source me: keep the desktop off the GPU while an arm is timed.
#
#   quiet_begin    sleep the display and keep it asleep (a keeper re-sleeps it every 30 s), but only
#                  while nobody is at the machine: with input in the last QUIET_IDLE_S seconds
#                  (default 300) the display is left alone
#   quiet_end      stop the keeper (the display wakes on the next key press)
#   quiet_wait     block until nobody has touched the machine for QUIET_IDLE_S seconds, at most
#                  $1 seconds (default six hours); returns 1 if the desk never went quiet
#   quiet_state    one line: display asleep or not, seconds since the last input, GPU busy %
#
# Someone using the desktop must never have the display slept under them: on an HDMI monitor a
# forced sleep every 30 s reads as "invalid format" and a dropped link. An arm timed with the
# display awake is not quiet: quiet_state records it, and such an arm is rerun, not trusted.
#
# The window server composites on the same GPU the model runs on. With a video playing on a 4.6K
# display it holds 36 % of the device with no model loaded, and decode reads 8 to 14 % low; with the
# display asleep it holds 0 %. Sleeping the display changes nothing else and input wakes it.
_QUIET_KEEPER_PID=""

display_asleep() { system_profiler SPDisplaysDataType 2>/dev/null | grep -q "Display Asleep: Yes"; }

input_idle_s() { ioreg -c IOHIDSystem | awk '/HIDIdleTime/ {printf "%d", $NF/1000000000; exit}'; }

# Sleep the display unless it already is, or someone touched the keyboard or mouse recently.
_quiet_sleep_if_away() {
    display_asleep && return 0
    [ "$(input_idle_s)" -ge "${QUIET_IDLE_S:-300}" ] 2>/dev/null || return 0
    pmset displaysleepnow
}

quiet_state() {
    local idle busy asleep=no
    display_asleep && asleep=yes
    idle=$(input_idle_s)
    busy=$(ioreg -r -d 1 -c IOAccelerator 2>/dev/null | sed -n 's/.*"Device Utilization %"=\([0-9]*\).*/\1/p' | head -1)
    echo "display asleep: $asleep; input idle ${idle:-?} s; GPU busy ${busy:-?} %"
}

quiet_wait() {
    local limit=${1:-21600} waited=0
    while [ "$(input_idle_s)" -lt "${QUIET_IDLE_S:-300}" ] 2>/dev/null; do
        [ "$waited" -ge "$limit" ] && return 1
        sleep 20; waited=$((waited + 20))
    done
    return 0
}

quiet_begin() {
    [ -n "$_QUIET_KEEPER_PID" ] && return 0
    _quiet_sleep_if_away
    ( while true; do sleep 30; _quiet_sleep_if_away; done ) > /dev/null 2>&1 &
    _QUIET_KEEPER_PID=$!
    sleep 5
}

quiet_end() {
    [ -n "$_QUIET_KEEPER_PID" ] && kill "$_QUIET_KEEPER_PID" 2>/dev/null
    _QUIET_KEEPER_PID=""
}
