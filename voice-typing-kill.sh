#!/bin/bash
# Cancel voice typing (bind to a hotkey, e.g. Super+G). Pending speech is discarded (nothing is pasted);
# if the process does not exit within 2 s (hung or suspended), it is killed.
ND_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
PIDFILE="${XDG_RUNTIME_DIR:-/tmp}/voice-typing.pid"

PID=$(cat "$PIDFILE" 2>/dev/null)
if [ -z "$PID" ] || ! grep -qa "nerd-dictation" "/proc/$PID/cmdline" 2>/dev/null; then
    notify-send --transient -t 1500 -u low "Voice Typing" "Not running"
    exit 0
fi

"$ND_DIR/.venv/bin/python" "$ND_DIR/nerd-dictation" cancel
kill -CONT "$PID" 2>/dev/null # a suspended sherpa process must run to see the cancel
for _ in $(seq 20); do
    kill -0 "$PID" 2>/dev/null || break
    sleep 0.1
done
if kill -0 "$PID" 2>/dev/null; then
    kill -KILL "$PID"
    notify-send -t 3000 -u normal "Voice Typing" "Killed (not responding)"
else
    notify-send --transient -t 1500 -u low "Voice Typing" "Cancelled"
fi
rm -f "$PIDFILE"
