#!/usr/bin/env bash
set -euo pipefail

# Resolve repo root from git (or script location); override with ROOT env var.
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(git -C "${SCRIPT_DIR}" rev-parse --show-toplevel 2>/dev/null || dirname "${SCRIPT_DIR}")}"
TOOLCHAIN_ROOT="${HEXRT_TOOLCHAIN_ROOT:-${ROOT}/third_party}"
SDK="${HEXRT_HEXAGON_SDK:-${HEXAGON_SDK_ROOT:-${TOOLCHAIN_ROOT}/hexagon-sdk/6.7.0.0}}"
TOOLS="${HEXRT_HEXAGON_TOOLS:-${HEXAGON_TOOLS_ROOT:-${SDK}/tools/HEXAGON_Tools/21.0.04/Tools}}"
if [ -n "${HEXRT_LLVM_BIN:-}" ]; then
    LLVM_BIN="${HEXRT_LLVM_BIN}"
elif [ -x "${TOOLCHAIN_ROOT}/hexagon-llvm/aarch64-linux-gnu/bin/hexagon-clang" ]; then
    LLVM_BIN="${TOOLCHAIN_ROOT}/hexagon-llvm/aarch64-linux-gnu/bin"
else
    LLVM_BIN="${TOOLS}/bin"
fi
HEX_CC="${LLVM_BIN}/hexagon-clang"
if [ -x "${LLVM_BIN}/hexagon-ld.lld" ]; then
    HEX_LD="${LLVM_BIN}/hexagon-ld.lld"
else
    HEX_LD="${LLVM_BIN}/hexagon-ld"
fi
QURT="${SDK}/rtos/qurt/computev73"
OUT_DIR="${OUT_DIR:-${ROOT}/build}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${ROOT}/../tries/llama.cpp}"

mkdir -p "${OUT_DIR}"

build_one() {
    local SRC="$1"
    local OBJ="$2"
    local SO="$3"
    local SYM="$4"

    echo "[hexrt-skel] Compiling ${SO} via ${HEX_CC} (Hexagon v73 + HVX 128B)..."

    "${HEX_CC}" \
        --target=hexagon-unknown-none-elf \
        -mv73 -mhvx=v73 -mhvx-length=128B \
        -O3 -fpic -G0 \
        -fno-zero-initialized-in-bss \
        -Wall -Wextra -Wno-unused-parameter \
        -I"${ROOT}/include" \
        -I"${SDK}/incs" \
        -I"${SDK}/incs/stddef" \
        -I"${SDK}/ipc/fastrpc/incs" \
        -I"${QURT}/include" \
        -I"${QURT}/include/qurt" \
        -I"${QURT}/include/posix" \
        -I"${TOOLS}/target/hexagon/include" \
        -c "${SRC}" \
        -o "${OUT_DIR}/${OBJ}"

    "${HEX_LD}" \
        -shared -G0 -Bsymbolic \
        --hash-style=sysv \
        --no-rosegment \
        -z norelro \
        -z separate-loadable-segments \
        -z max-page-size=4096 \
        -z common-page-size=4096 \
        --wrap=malloc --wrap=calloc --wrap=free --wrap=realloc --wrap=memalign \
        -soname "${SO}" \
        -L"${TOOLS}/target/hexagon/lib/v73/G0/pic" \
        -L"${TOOLS}/target/hexagon/lib/v73/G0" \
        "${TOOLS}/target/hexagon/lib/v73/G0/pic/initS.o" \
        "${OUT_DIR}/${OBJ}" \
        --unresolved-symbols=ignore-all \
        -lm -lc -lgcc \
        "${TOOLS}/target/hexagon/lib/v73/G0/pic/finiS.o" \
        -o "${OUT_DIR}/${SO}"

    # Append SWIV metadata if htp-swiv.py is available (matches llama.cpp v73 skel format)
    if [ -f "${LLAMA_CPP_DIR}/ggml/src/ggml-hexagon/htp/htp-swiv.py" ]; then
        python3 "${LLAMA_CPP_DIR}/ggml/src/ggml-hexagon/htp/htp-swiv.py" \
            -i "${OUT_DIR}/${SO}" -o "${OUT_DIR}/${SO}" || true
    fi

    readelf -h "${OUT_DIR}/${SO}" | grep -E "Class|Machine|Type|Flags"
    nm -D "${OUT_DIR}/${SO}" | grep "${SYM}"
    ls -lh "${OUT_DIR}/${SO}"
}

build_one "${ROOT}/skel/hexrt_skel.c"     "hexrt_skel.o"     "libhexrt_skel.so"     "hexrt_skel_handle_invoke"
build_one "${ROOT}/skel/hexrt_llm_skel.c" "hexrt_llm_skel.o" "libhexrt_llm_skel.so" "hexrt_llm_skel_handle_invoke"
