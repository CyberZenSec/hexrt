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
QURT_ROOT="${SDK}/rtos/qurt"
OUT_DIR="${OUT_DIR:-${ROOT}/build}"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-${ROOT}/../tries/llama.cpp}"
HEXRT_ARCH="${HEXRT_ARCH:-v73}"
HEXRT_EXTRA_ARCHS="${HEXRT_EXTRA_ARCHS:-}"

mkdir -p "${OUT_DIR}"

resolve_qurt_dir() {
    local ARCH="$1"
    if [ -d "${QURT_ROOT}/compute${ARCH}/include" ]; then
        echo "${QURT_ROOT}/compute${ARCH}"
    else
        echo "[hexrt-skel] Warning: ${QURT_ROOT}/compute${ARCH} not found, falling back to computev73 headers" >&2
        echo "${QURT_ROOT}/computev73"
    fi
}

resolve_lib_dir() {
    local ARCH="$1"
    if [ -d "${TOOLS}/target/hexagon/lib/${ARCH}/G0/pic" ]; then
        echo "${TOOLS}/target/hexagon/lib/${ARCH}"
    else
        echo "[hexrt-skel] Warning: ${TOOLS}/target/hexagon/lib/${ARCH}/G0/pic not found, falling back to v73 libs" >&2
        echo "${TOOLS}/target/hexagon/lib/v73"
    fi
}

clang_supports_arch() {
    local ARCH="$1"
    "${HEX_CC}" --target=hexagon-unknown-none-elf "-m${ARCH}" "-mhvx=${ARCH}" -mhvx-length=128B \
        -x c -c - -o /dev/null <<< "int _hexrt_arch_probe(void) { return 0; }" >/dev/null 2>&1
}

build_one() {
    local ARCH="$1"
    local SRC="$2"
    local OBJ="$3"
    local SO="$4"
    local SYM="$5"

    local QURT_DIR
    local LIB_DIR
    QURT_DIR="$(resolve_qurt_dir "${ARCH}")"
    LIB_DIR="$(resolve_lib_dir "${ARCH}")"

    echo "[hexrt-skel] Compiling ${SO} via ${HEX_CC} (Hexagon ${ARCH} + HVX 128B)..."

    "${HEX_CC}" \
        --target=hexagon-unknown-none-elf \
        "-m${ARCH}" "-mhvx=${ARCH}" -mhvx-length=128B \
        -DHEXRT_LLM_SKEL_SONAME="\"${SO}\"" \
        -O3 -fpic -G0 \
        -fno-zero-initialized-in-bss \
        -Wall -Wextra -Wno-unused-parameter \
        -I"${ROOT}/include" \
        -I"${SDK}/incs" \
        -I"${SDK}/incs/stddef" \
        -I"${SDK}/ipc/fastrpc/incs" \
        -I"${QURT_DIR}/include" \
        -I"${QURT_DIR}/include/qurt" \
        -I"${QURT_DIR}/include/posix" \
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
        -L"${LIB_DIR}/G0/pic" \
        -L"${LIB_DIR}/G0" \
        "${LIB_DIR}/G0/pic/initS.o" \
        "${OUT_DIR}/${OBJ}" \
        --unresolved-symbols=ignore-all \
        -lm -lc -lgcc \
        "${LIB_DIR}/G0/pic/finiS.o" \
        -o "${OUT_DIR}/${SO}"

    # Append SWIV metadata if htp-swiv.py is available (matches llama.cpp skel format)
    if [ -f "${LLAMA_CPP_DIR}/ggml/src/ggml-hexagon/htp/htp-swiv.py" ]; then
        python3 "${LLAMA_CPP_DIR}/ggml/src/ggml-hexagon/htp/htp-swiv.py" \
            -i "${OUT_DIR}/${SO}" -o "${OUT_DIR}/${SO}" || true
    fi

    readelf -h "${OUT_DIR}/${SO}" | grep -E "Class|Machine|Type|Flags"
    nm -D "${OUT_DIR}/${SO}" | grep "${SYM}"
    ls -lh "${OUT_DIR}/${SO}"
}

build_arch_pair() {
    local ARCH="$1"
    local SUFFIX="$2"
    build_one "${ARCH}" "${ROOT}/skel/hexrt_skel.c"     "hexrt_skel${SUFFIX}.o"     "libhexrt_skel${SUFFIX}.so"     "hexrt_skel_handle_invoke"
    build_one "${ARCH}" "${ROOT}/skel/hexrt_llm_skel.c" "hexrt_llm_skel${SUFFIX}.o" "libhexrt_llm_skel${SUFFIX}.so" "hexrt_llm_skel_handle_invoke"
}

if [ "${HEXRT_ARCH}" = "v73" ]; then
    build_arch_pair "v73" ""
else
    build_arch_pair "${HEXRT_ARCH}" "_${HEXRT_ARCH}"
fi

if [ -n "${HEXRT_EXTRA_ARCHS}" ]; then
    EXTRA_LIST="${HEXRT_EXTRA_ARCHS//,/ }"
    for ARCH in ${EXTRA_LIST}; do
        [ -z "${ARCH}" ] && continue
        if [ "${ARCH}" = "${HEXRT_ARCH}" ]; then
            continue
        fi
        if ! clang_supports_arch "${ARCH}"; then
            echo "[hexrt-skel] Skipping unsupported Hexagon arch '${ARCH}' for ${HEX_CC}" >&2
            continue
        fi
        if [ "${ARCH}" = "v73" ]; then
            build_arch_pair "v73" ""
        else
            build_arch_pair "${ARCH}" "_${ARCH}"
        fi
    done
fi
