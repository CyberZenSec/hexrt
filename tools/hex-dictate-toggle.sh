#!/usr/bin/env bash
# hex-dictate-toggle.sh — start/stop the continuous dictation HUD.
#
#   hex-dictate-toggle.sh start    # show HUD + start listening (inserts text)
#   hex-dictate-toggle.sh stop     # stop listening
#   hex-dictate-toggle.sh toggle   # default
#   hex-dictate-toggle.sh status
#
# Bind `toggle` to a key in Hyprland, e.g.:
#   bind = SUPER, D, exec, ${HEXRT_ROOT:-$HOME/Work/hexrt}/tools/hex-dictate-toggle.sh toggle
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QML="$ROOT/tools/hex-dictate-overlay.qml"
PIDFILE="/tmp/hex-dictate-hud.pid"
LOG="/tmp/hex-dictate-hud.log"

is_running() {
    [ -f "$PIDFILE" ] && kill -0 "$(cat "$PIDFILE")" 2>/dev/null
}

start() {
    if is_running; then
        echo "already running pid $(cat "$PIDFILE")"
        return 0
    fi
    setsid quickshell -p "$QML" >"$LOG" 2>&1 &
    echo $! >"$PIDFILE"
    echo "started hud pid $! (log $LOG)"
}

stop() {
    if ! is_running; then
        echo "not running"
        rm -f "$PIDFILE"
        return 0
    fi
    local pid
    pid="$(cat "$PIDFILE")"
    kill -- "-$pid" 2>/dev/null || kill "$pid" 2>/dev/null || true
    rm -f "$PIDFILE"
    echo "stopped"
}

case "${1:-toggle}" in
    start) start ;;
    stop) stop ;;
    status)
        if is_running; then echo "running pid $(cat "$PIDFILE")"; else echo "stopped"; fi
        ;;
    toggle | "") if is_running; then stop; else start; fi ;;
    *)
        echo "usage: $0 [start|stop|status|toggle]" >&2
        exit 2
        ;;
esac
