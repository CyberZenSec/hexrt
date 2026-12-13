#!/usr/bin/env bash
# hexrt-doctor.sh — read-only diagnostics for the hexrt Hexagon NPU stack.
#
# Exits 0 by default (report only). With --strict, exits 1 if any required
# check fails. Never requires sudo, never kills anything.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "${SCRIPT_DIR}")"

STRICT=0
[ "${1:-}" = "--strict" ] && STRICT=1

FAILED=0

ok()   { printf '  [ OK ] %s\n' "$1"; }
warn() { printf '  [WARN] %s\n' "$1"; }
bad()  { printf '  [FAIL] %s\n' "$1"; FAILED=1; }
head_() { printf '\n== %s ==\n' "$1"; }

# --- Required-check wrapper ---------------------------------------------------
# req <description> <command...>: run command, mark FAIL only in --strict mode
# when the command fails; always report status.
req() {
    local desc="$1"; shift
    if "$@" >/dev/null 2>&1; then
        ok "${desc}"
    else
        if [ "${STRICT}" -eq 1 ]; then bad "${desc}"; else warn "${desc}"; fi
    fi
}

echo "hexrt-doctor: read-only NPU stack diagnostics (strict=${STRICT})"

# --- System -------------------------------------------------------------------
head_ "System"
ok "SoC machine: $(cat /proc/device-tree/model 2>/dev/null | tr -d '\0' || uname -m)"
ok "Kernel: $(uname -r)"
ok "Arch: $(uname -m)"

# --- FastRPC / DSP devices ------------------------------------------------------
head_ "FastRPC / DSP"
if [ -e /dev/fastrpc-cdsp ]; then
    ok "/dev/fastrpc-cdsp present"
    owners="$(fuser /dev/fastrpc-cdsp 2>/dev/null || true)"
    if [ -n "${owners}" ]; then
        warn "/dev/fastrpc-cdsp held by PIDs: ${owners}"
        for pid in ${owners}; do
            [ -n "${pid}" ] && ok "  pid ${pid}: $(ps -o comm= -p "${pid}" 2>/dev/null || echo '?')"
        done
    else
        ok "/dev/fastrpc-cdsp not held by any process"
    fi
else
    if [ "${STRICT}" -eq 1 ]; then bad "/dev/fastrpc-cdsp missing"; else warn "/dev/fastrpc-cdsp missing"; fi
fi
if [ -e /dev/dri ]; then
    ok "/dev/dri present"
else
    warn "/dev/dri missing (no GPU render node)"
fi

# --- Libraries -------------------------------------------------------------------
head_ "Libraries"
find_lib() {
    local name="$1"
    find /usr/lib /usr/local/lib -maxdepth 3 -name "${name}*" 2>/dev/null | head -3
}
for lib in libcdsprpc libQnnHtp libhexrt_skel.so; do
    hits="$(find_lib "${lib}")"
    if [ -n "${hits}" ]; then
        ok "${lib}:"
        echo "${hits}" | sed 's/^/         /'
    else
        if [ "${STRICT}" -eq 1 ]; then bad "${lib} not found in /usr/lib or /usr/local/lib"; else warn "${lib} not found in /usr/lib or /usr/local/lib"; fi
    fi
done

# --- Models -----------------------------------------------------------------------
head_ "Models"
if [ -f "${ROOT}/models/manifest.json" ]; then
    ok "models/manifest.json present"
else
    if [ "${STRICT}" -eq 1 ]; then bad "models/manifest.json missing"; else warn "models/manifest.json missing"; fi
fi

# --- PipeWire ---------------------------------------------------------------------
head_ "PipeWire"
if command -v pipewire >/dev/null 2>&1 || command -v wpctl >/dev/null 2>&1; then
    ok "pipewire tooling available ($(command -v wpctl || command -v pipewire))"
    if pgrep -x pipewire >/dev/null 2>&1; then
        ok "pipewire daemon running"
    else
        warn "pipewire daemon not running"
    fi
else
    if [ "${STRICT}" -eq 1 ]; then bad "PipeWire not installed"; else warn "PipeWire not installed"; fi
fi

# --- Optional deps (never fail) ------------------------------------------------------
head_ "Optional deps"
if [ -d "${ROOT}/third_party/whisper.cpp" ]; then
    ok "whisper.cpp vendored at third_party/whisper.cpp"
else
    warn "whisper.cpp not vendored (ASR features limited)"
fi
LLAMA_DIR=""
for cand in "${ROOT}/third_party/llama.cpp" "${ROOT}/../tries/llama.cpp" "${ROOT}/../llama.cpp"; do
    if [ -d "${cand}" ]; then LLAMA_DIR="${cand}"; break; fi
done
if [ -n "${LLAMA_DIR}" ]; then
    ok "llama.cpp found at ${LLAMA_DIR}"
else
    warn "llama.cpp not found (LLM features limited)"
fi

# --- Disk -------------------------------------------------------------------------
head_ "Disk"
df -h "${ROOT}" | sed 's/^/  /'
avail_kb="$(df -Pk "${ROOT}" | awk 'NR==2 {print $4}')"
if [ -n "${avail_kb}" ] && [ "${avail_kb}" -lt 1048576 ]; then
    warn "less than 1 GiB free on ${ROOT}"
else
    ok "sufficient disk free"
fi

# --- Verdict ---------------------------------------------------------------------------
echo
if [ "${FAILED}" -ne 0 ]; then
    if [ "${STRICT}" -eq 1 ]; then
        echo "hexrt-doctor: STRICT — one or more required checks failed."
        exit 1
    fi
    echo "hexrt-doctor: completed with warnings."
    exit 0
fi
echo "hexrt-doctor: all checks passed."
exit 0
