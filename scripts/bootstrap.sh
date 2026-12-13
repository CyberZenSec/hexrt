#!/usr/bin/env bash
# bootstrap.sh — one-command hexrt build: sync venv, configure, build, doctor, test.
#
# Usage:
#   scripts/bootstrap.sh [--no-sync] [--no-build] [--no-test] [--with-asr] [--build-dir DIR]
#
#   --no-sync      skip `uv sync --frozen`
#   --no-build     skip configure+build
#   --no-test      skip ctest
#   --with-asr     build whisper.cpp Parakeet HTP (requires network + LLAMA_HEX_ROOT)
#   --build-dir    configure into DIR instead of the `dev` preset's build/
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "${SCRIPT_DIR}")"

NO_SYNC=0
NO_BUILD=0
NO_TEST=0
WITH_ASR="${HEXRT_WITH_ASR:-0}"
BUILD_DIR=""

while [ $# -gt 0 ]; do
    case "$1" in
        --no-sync)  NO_SYNC=1; shift ;;
        --no-build) NO_BUILD=1; shift ;;
        --no-test)  NO_TEST=1; shift ;;
        --with-asr) WITH_ASR=1; shift ;;
        --build-dir)
            [ $# -ge 2 ] || { echo "bootstrap: --build-dir requires a directory argument" >&2; exit 2; }
            BUILD_DIR="$2"; shift 2 ;;
        -h|--help)
            sed -n '2,10p' "$0"; exit 0 ;;
        *)
            echo "bootstrap: unknown flag: $1" >&2; exit 2 ;;
    esac
done

# --- Prerequisite checks -----------------------------------------------------
for tool in uv cmake; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "bootstrap: required tool '${tool}' not found in PATH" >&2
        exit 1
    fi
done

cd "${ROOT}"

# --- Python venv ---------------------------------------------------------------
if [ "${NO_SYNC}" -eq 0 ]; then
    echo "[bootstrap] uv sync --frozen"
    uv sync --frozen
fi

if [ ! -x "${ROOT}/.venv/bin/python" ]; then
    echo "bootstrap: ${ROOT}/.venv/bin/python is missing after sync." >&2
    echo "  Run 'uv sync --frozen' (drop --no-sync) or install uv and retry." >&2
    exit 1
fi

# --- Optional hermetic ASR dependency -----------------------------------------
if [ -n "${BUILD_DIR}" ]; then
    BUILD_DIR="$(realpath -m "${BUILD_DIR}")"
fi
HTP_BUILD="${BUILD_DIR:-${ROOT}/build}/whisper-htp"
if [ "${WITH_ASR}" = "1" ] && [ ! -f "${HTP_BUILD}/bin/libparakeet.so" ]; then
    echo "[bootstrap] building whisper.cpp Parakeet HTP"
    WHISPER_HTP_BUILD="${HTP_BUILD}" "${SCRIPT_DIR}/build-whisper-htp.sh"
fi

# --- Configure + build ----------------------------------------------------------
if [ "${NO_BUILD}" -eq 0 ]; then
    if [ -n "${BUILD_DIR}" ]; then
        echo "[bootstrap] cmake -S ${ROOT} -B ${BUILD_DIR} (RelWithDebInfo)"
        cmake -S "${ROOT}" -B "${BUILD_DIR}" \
            -DCMAKE_BUILD_TYPE=RelWithDebInfo \
            -DPython3_EXECUTABLE="${ROOT}/.venv/bin/python" \
            -DWHISPER_HTP_BUILD="${HTP_BUILD}"
        echo "[bootstrap] cmake --build ${BUILD_DIR} -j$(nproc)"
        cmake --build "${BUILD_DIR}" -j"$(nproc)"
    else
        echo "[bootstrap] cmake --preset dev"
        cmake --preset dev
        echo "[bootstrap] cmake --build --preset dev"
        cmake --build --preset dev -j"$(nproc)"
    fi
fi

# --- Diagnostics (warn only) ------------------------------------------------------
if [ -x "${SCRIPT_DIR}/hexrt-doctor.sh" ]; then
    echo "[bootstrap] hexrt-doctor (diagnostics, non-fatal)"
    "${SCRIPT_DIR}/hexrt-doctor.sh" || echo "[bootstrap] WARNING: hexrt-doctor reported issues (continuing)"
fi

# --- Tests --------------------------------------------------------------------------
if [ "${NO_TEST}" -eq 0 ]; then
    if [ -n "${BUILD_DIR}" ]; then
        echo "[bootstrap] ctest --test-dir ${BUILD_DIR} --output-on-failure"
        ctest --test-dir "${BUILD_DIR}" --output-on-failure
    else
        echo "[bootstrap] ctest --preset dev --output-on-failure"
        ctest --preset dev --output-on-failure
    fi
fi

echo "[bootstrap] done."
