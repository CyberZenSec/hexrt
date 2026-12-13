#!/usr/bin/env bash
# build-whisper-htp.sh — reproducible whisper.cpp Parakeet HTP build.
#
# The ASR daemon links libparakeet.so, which is not part of the upstream
# whisper.cpp release: it is whisper.cpp at a pinned commit plus
# patches/whisper-cpp-parakeet-hexagon-htp.patch. This script fetches exactly that source,
# verifies the patch is clean, and builds it against an existing llama.cpp
# Hexagon build (libggml*.so + headers).
#
# Usage:
#   scripts/build-whisper-htp.sh [--force-clone]
#
# Environment:
#   LLAMA_HEX_ROOT   llama.cpp Hexagon install root (default: ~/Work/tries/llama-snapdragon/llama-b13083)
#   WHISPER_SRC      source checkout (default: <repo>/third_party/whisper.cpp)
#   WHISPER_HTP_BUILD build directory (default: <repo>/build/whisper-htp)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(dirname "${SCRIPT_DIR}")"

WHISPER_REPO="${WHISPER_REPO:-https://github.com/ggml-org/whisper.cpp.git}"
WHISPER_COMMIT="${WHISPER_COMMIT:-45acbbae461c975622bdb6093176b6ddabd1b9ff}"
WHISPER_SRC="${WHISPER_SRC:-${ROOT}/third_party/whisper.cpp}"
WHISPER_HTP_BUILD="${WHISPER_HTP_BUILD:-${ROOT}/build/whisper-htp}"
LLAMA_HEX_ROOT="${LLAMA_HEX_ROOT:-${HOME}/Work/tries/llama-snapdragon/llama-b13083}"
PATCH="${ROOT}/patches/whisper-cpp-parakeet-hexagon-htp.patch"
FORCE_CLONE=0

while [ $# -gt 0 ]; do
    case "$1" in
        --force-clone) FORCE_CLONE=1; shift ;;
        -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
        *) echo "build-whisper-htp: unknown flag: $1" >&2; exit 2 ;;
    esac
done

for tool in git cmake; do
    command -v "${tool}" >/dev/null 2>&1 || {
        echo "build-whisper-htp: required tool '${tool}' not found" >&2
        exit 1
    }
done
[ -f "${PATCH}" ] || { echo "build-whisper-htp: missing ${PATCH}" >&2; exit 1; }
[ -f "${LLAMA_HEX_ROOT}/lib/libggml.so" ] || {
    echo "build-whisper-htp: LLAMA_HEX_ROOT=${LLAMA_HEX_ROOT} has no lib/libggml.so" >&2
    exit 1
}

if [ "${FORCE_CLONE}" -eq 1 ] && [ -d "${WHISPER_SRC}" ]; then
    rm -rf "${WHISPER_SRC}"
fi
if [ ! -d "${WHISPER_SRC}/.git" ]; then
    mkdir -p "$(dirname "${WHISPER_SRC}")"
    echo "[whisper-htp] cloning ${WHISPER_REPO}"
    git clone --filter=blob:none "${WHISPER_REPO}" "${WHISPER_SRC}"
fi

echo "[whisper-htp] checking out ${WHISPER_COMMIT}"
git -C "${WHISPER_SRC}" fetch --depth=1 origin "${WHISPER_COMMIT}"
git -C "${WHISPER_SRC}" checkout --detach "${WHISPER_COMMIT}"

if git -C "${WHISPER_SRC}" apply --reverse --check "${PATCH}" 2>/dev/null; then
    echo "[whisper-htp] patch already applied"
else
    git -C "${WHISPER_SRC}" apply --check "${PATCH}"
    git -C "${WHISPER_SRC}" apply "${PATCH}"
fi

echo "[whisper-htp] configuring ${WHISPER_HTP_BUILD}"
cmake -S "${WHISPER_SRC}" -B "${WHISPER_HTP_BUILD}" \
    -DCMAKE_BUILD_TYPE=RelWithDebInfo \
    -DCMAKE_PREFIX_PATH="${LLAMA_HEX_ROOT}" \
    -DWHISPER_USE_SYSTEM_GGML=ON \
    -DGGML_LIBRARY="${LLAMA_HEX_ROOT}/lib/libggml.so" \
    -DGGML_BASE_LIBRARY="${LLAMA_HEX_ROOT}/lib/libggml-base.so" \
    -DGGML_CPU_LIBRARY="${LLAMA_HEX_ROOT}/lib/libggml-cpu.so" \
    -DGGML_HEXAGON_LIBRARY="${LLAMA_HEX_ROOT}/lib/libggml-hexagon.so" \
    -DWHISPER_BUILD_EXAMPLES=ON \
    -DWHISPER_BUILD_TESTS=OFF

echo "[whisper-htp] building parakeet"
cmake --build "${WHISPER_HTP_BUILD}" --target parakeet -j"$(nproc)"

test -f "${WHISPER_HTP_BUILD}/bin/libparakeet.so"
echo "[whisper-htp] OK: ${WHISPER_HTP_BUILD}/bin/libparakeet.so"
