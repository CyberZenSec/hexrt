cmake_minimum_required(VERSION 3.20)
project(hexrt VERSION 0.2.1 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

add_compile_options(-Wall -Wextra -Wpedantic)

include_directories(${CMAKE_SOURCE_DIR}/include)

# Phase 1: cdsp-sysmon library + hexstat CLI
add_library(cdsp_sysmon SHARED src/sysmon/sysmon.c)
target_include_directories(cdsp_sysmon PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(cdsp_sysmon PRIVATE dl m)
set_target_properties(cdsp_sysmon PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

add_library(cdsp_sysmon_static STATIC src/sysmon/sysmon.c)
target_include_directories(cdsp_sysmon_static PUBLIC ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(cdsp_sysmon_static PRIVATE dl m)

add_executable(hexstat tools/hexstat.cpp)
target_link_libraries(hexstat PRIVATE cdsp_sysmon_static dl m)

# Phase 2.1: libhexrt core runtime (FastRPC + DMA-BUF + Multi-PD pool)
#
# The generic CI image has no Qualcomm SDK. When <fastrpc/remote.h> is absent,
# compile against the minimal ABI in compat/ and link the error-returning stub
# instead of libcdsprpc. Snapdragon hosts keep the real SDK.
option(HEXRT_USE_COMPAT_FASTRPC
    "Build the bundled error-returning FastRPC stub even when the SDK is present"
    OFF)
if(HEXRT_USE_COMPAT_FASTRPC)
    set(HEXRT_FASTRPC_INCLUDE_DIR "")
else()
    find_path(HEXRT_FASTRPC_INCLUDE_DIR NAMES fastrpc/remote.h)
endif()
if(HEXRT_FASTRPC_INCLUDE_DIR)
    set(HEXRT_CDSPRPC_LIBRARY cdsprpc)
    message(STATUS "FastRPC: system SDK at ${HEXRT_FASTRPC_INCLUDE_DIR}")
else()
    set(HEXRT_FASTRPC_INCLUDE_DIR "${CMAKE_SOURCE_DIR}/compat")
    add_library(cdsprpc_stub SHARED compat/cdsprpc_stub.c)
    target_include_directories(cdsprpc_stub PUBLIC "${CMAKE_SOURCE_DIR}/compat")
    set_target_properties(cdsprpc_stub PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 0
    )
    set(HEXRT_CDSPRPC_LIBRARY cdsprpc_stub)
    message(STATUS "FastRPC: system SDK not found; building compat stub")
endif()

add_library(hexrt_core SHARED
    src/core/hexrt_core.cpp
    src/core/hexrt_pool.cpp
)
target_include_directories(hexrt_core PUBLIC
    ${CMAKE_SOURCE_DIR}/include
    ${HEXRT_FASTRPC_INCLUDE_DIR}
)
target_link_libraries(hexrt_core PUBLIC cdsp_sysmon_static ${HEXRT_CDSPRPC_LIBRARY} dl m pthread)
set_target_properties(hexrt_core PROPERTIES
    VERSION ${PROJECT_VERSION}
    SOVERSION 0
)

add_executable(hexrt_core_bench benchmarks/hexrt_core_bench.cpp)
target_link_libraries(hexrt_core_bench PRIVATE hexrt_core)

add_executable(hexrt_skel_bench benchmarks/hexrt_skel_bench.cpp)
target_link_libraries(hexrt_skel_bench PRIVATE dl m)

# Phase 6.1: Custom 2-bit / 1.58-bit Ternary HVX vlut16 LLM Engine Benchmark
add_executable(hex_llm_bench src/llm/hex_llm_engine.cpp)
target_link_libraries(hex_llm_bench PRIVATE hexrt_core dl m)

# Phase 9: hex-llm v2 Bare-Metal Hexagon v73 HVX LLM Runtime, CLI & OpenAI Server
add_library(hexrt_llm STATIC
    src/llm/hex_llm_tokenizer.cpp
    src/llm/hex_llm_runtime.cpp
    src/llm/hex_llm_server.cpp
)
target_include_directories(hexrt_llm PUBLIC ${CMAKE_SOURCE_DIR}/include ${CMAKE_SOURCE_DIR}/src/llm)
target_link_libraries(hexrt_llm PUBLIC hexrt_core dl m pthread)

add_executable(hex-llm src/llm/hex_llm_cli.cpp)
target_link_libraries(hex-llm PRIVATE hexrt_llm)

add_executable(test_hex_llm tests/test_hex_llm.cpp)
target_link_libraries(test_hex_llm PRIVATE hexrt_core dl m)

# Phase 2.3: Qualcomm QAIRT 2.52 Linux aarch64 HTP FastRPC shim
add_library(hexrt_qnn_fix SHARED src/core/qnn_fd_fix.c)
target_link_libraries(hexrt_qnn_fix PRIVATE dl)

# Phase 3: Adreno X1-45 Zero-Copy DMA-BUF EGL/GLES 3.1 Post-Processor (SSAA + RCAS + Temporal + IGN)
#
# EGL/GLES/GBM are optional so a generic Linux runner can build the rest of the
# project. The target (and its test) only exist when the development headers and
# libraries are installed.
find_path(HEXRT_EGL_INCLUDE_DIR NAMES EGL/egl.h)
find_library(HEXRT_EGL_LIBRARY NAMES EGL)
find_path(HEXRT_GLES_INCLUDE_DIR NAMES GLES3/gl3.h)
find_library(HEXRT_GLES_LIBRARY NAMES GLESv2)
find_path(HEXRT_GBM_INCLUDE_DIR NAMES gbm.h)
find_library(HEXRT_GBM_LIBRARY NAMES gbm)
if(HEXRT_EGL_INCLUDE_DIR AND HEXRT_EGL_LIBRARY
   AND HEXRT_GLES_INCLUDE_DIR AND HEXRT_GLES_LIBRARY
   AND HEXRT_GBM_INCLUDE_DIR AND HEXRT_GBM_LIBRARY)
    add_library(hex_gl_post SHARED src/vision/hex_gl_post.cpp)
    target_include_directories(hex_gl_post PUBLIC ${CMAKE_SOURCE_DIR}/include
        PRIVATE ${CMAKE_SOURCE_DIR}/src/vision
                ${HEXRT_EGL_INCLUDE_DIR} ${HEXRT_GLES_INCLUDE_DIR} ${HEXRT_GBM_INCLUDE_DIR})
    target_link_libraries(hex_gl_post PRIVATE
        ${HEXRT_EGL_LIBRARY} ${HEXRT_GLES_LIBRARY} ${HEXRT_GBM_LIBRARY})

    add_executable(hex_gl_post_bench benchmarks/hex_gl_post_bench.cpp)
    target_link_libraries(hex_gl_post_bench PRIVATE hex_gl_post hexrt_core)
else()
    message(STATUS "hex_gl_post disabled: EGL/GLES/GBM development files not found")
endif()

# Phase 4: Native PipeWire real-time audio bridge (libpipewire-0.3)
find_package(PkgConfig QUIET)
if(PkgConfig_FOUND)
    pkg_check_modules(PIPEWIRE QUIET libpipewire-0.3)
endif()
if(PIPEWIRE_FOUND)
    add_library(hex_pw_bridge SHARED src/audio/hex_pw_bridge.c)
    target_include_directories(hex_pw_bridge PRIVATE ${PIPEWIRE_INCLUDE_DIRS})
    target_link_libraries(hex_pw_bridge PRIVATE ${PIPEWIRE_LIBRARIES})
    target_compile_options(hex_pw_bridge PRIVATE -Wno-pedantic)
endif()

set(LLAMA_HEX_ROOT "$ENV{HOME}/Work/tries/llama-snapdragon/llama-b13083"
    CACHE PATH "llama.cpp Hexagon build root (override with -DLLAMA_HEX_ROOT=...)")
if(EXISTS "${LLAMA_HEX_ROOT}/lib/libggml.so")
    add_executable(hexrt_htp_bench benchmarks/hexrt_htp_bench.cpp)
    target_include_directories(hexrt_htp_bench PRIVATE "${LLAMA_HEX_ROOT}/include")
    target_link_libraries(hexrt_htp_bench PRIVATE
        hexrt_core
        "${LLAMA_HEX_ROOT}/lib/libggml.so"
        "${LLAMA_HEX_ROOT}/lib/libggml-base.so"
    )
    set_target_properties(hexrt_htp_bench PROPERTIES
        BUILD_RPATH "${LLAMA_HEX_ROOT}/lib"
        INSTALL_RPATH "${LLAMA_HEX_ROOT}/lib"
    )
endif()

# Phase 8: Persistent Native Hexagon HTP v73 Parakeet TDT 0.6B v3 ASR Daemon & Superwhisper Worker
set(WHISPER_HTP_BUILD "${CMAKE_BINARY_DIR}/whisper-htp"
    CACHE PATH "whisper.cpp HTP build produced by scripts/build-whisper-htp.sh")
if(EXISTS "${WHISPER_HTP_BUILD}/bin/libparakeet.so" AND EXISTS "${LLAMA_HEX_ROOT}/lib/libggml.so")
    add_executable(hex-asr-daemon src/asr/hex_parakeet_daemon.cpp)
    target_include_directories(hex-asr-daemon PRIVATE
        "${CMAKE_SOURCE_DIR}/third_party/whisper.cpp/include"
        "${LLAMA_HEX_ROOT}/include"
    )
    target_link_libraries(hex-asr-daemon PRIVATE
        hexrt_core
        "${WHISPER_HTP_BUILD}/bin/libparakeet.so"
        "${LLAMA_HEX_ROOT}/lib/libggml.so"
        "${LLAMA_HEX_ROOT}/lib/libggml-base.so"
        pthread
    )
    set_target_properties(hex-asr-daemon PROPERTIES
        BUILD_RPATH "${WHISPER_HTP_BUILD}/bin;${LLAMA_HEX_ROOT}/lib;${CMAKE_BINARY_DIR}"
        INSTALL_RPATH "${WHISPER_HTP_BUILD}/bin;${LLAMA_HEX_ROOT}/lib;${CMAKE_BINARY_DIR}"
    )
endif()

# ---------------------------------------------------------------------------
# Testing: every test must PASS, SKIP (exit 77 + reason), or FAIL (exit 1) on
# a real regression. Never abort the suite on missing HTP hardware, skels or
# models. HEXRT_HIL_STRICT=1 turns hardware SKIPs into hard FAILs.
# ---------------------------------------------------------------------------
enable_testing()

# Prefer the repo venv when it has a working interpreter; otherwise fall back
# to any system Python3. Never hardcode a user path.
set(HEXRT_PYTHON "")
foreach(_candidate IN ITEMS "${Python3_EXECUTABLE}" "${CMAKE_SOURCE_DIR}/.venv/bin/python")
    if(_candidate AND EXISTS "${_candidate}")
        execute_process(
            COMMAND "${_candidate}" -c ""
            RESULT_VARIABLE _hexrt_py_rc
            OUTPUT_QUIET ERROR_QUIET)
        if(_hexrt_py_rc EQUAL 0)
            set(HEXRT_PYTHON "${_candidate}")
            break()
        endif()
    endif()
endforeach()
if(NOT HEXRT_PYTHON)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(HEXRT_PYTHON "${Python3_EXECUTABLE}")
endif()
message(STATUS "hexrt test interpreter: ${HEXRT_PYTHON}")

function(hexrt_add_test name)
    cmake_parse_arguments(T "" "" "COMMAND;LABELS" ${ARGN})
    add_test(NAME ${name} COMMAND ${T_COMMAND})
    set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 LABELS "${T_LABELS}")
endfunction()

add_executable(test_sysmon tests/test_sysmon.c)
target_link_libraries(test_sysmon PRIVATE cdsp_sysmon_static dl m)
hexrt_add_test(test_sysmon COMMAND test_sysmon LABELS "hil")

add_executable(test_sysmon_cache tests/test_sysmon_cache.c)
target_link_libraries(test_sysmon_cache PRIVATE cdsp_sysmon_static dl m)
hexrt_add_test(test_sysmon_cache COMMAND test_sysmon_cache LABELS "unit")

add_executable(test_hex_llm_server tests/test_hex_llm_server.cpp)
target_link_libraries(test_hex_llm_server PRIVATE hexrt_llm)
hexrt_add_test(test_hex_llm_server COMMAND test_hex_llm_server LABELS "unit")

if(EXISTS "${CMAKE_SOURCE_DIR}/tests/test_sleep_guard.py")
    hexrt_add_test(test_sleep_guard
        COMMAND ${HEXRT_PYTHON} -m unittest discover -s "${CMAKE_SOURCE_DIR}/tests" -p test_sleep_guard.py
        LABELS "unit")
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/tests/test_hex_llm_prepare.py")
    hexrt_add_test(test_hex_llm_prepare
        COMMAND ${HEXRT_PYTHON} -m unittest discover -s "${CMAKE_SOURCE_DIR}/tests" -p test_hex_llm_prepare.py
        LABELS "unit")
endif()

if(TARGET hexrt_core_bench)
    hexrt_add_test(test_core_bench COMMAND hexrt_core_bench LABELS "hil;bench")
endif()

if(TARGET hexrt_skel_bench)
    hexrt_add_test(test_skel_bench COMMAND hexrt_skel_bench LABELS "hil;bench")
endif()

if(TARGET hex_gl_post_bench)
    hexrt_add_test(test_gl_post COMMAND hex_gl_post_bench LABELS "hil;bench")
endif()

if(TARGET hex_llm_bench)
    # hex_llm_bench (src/llm/hex_llm_engine.cpp, not owned by this change) exits 1
    # when the CDSP skel cannot be opened. Wrap it so skel-unavailable failures
    # become SKIP (77) instead of a false FAIL.
    set(HEXRT_LLM_BENCH_PY "${CMAKE_BINARY_DIR}/hexrt_llm_bench_test.py")
    file(WRITE "${HEXRT_LLM_BENCH_PY}" [=[#!/usr/bin/env python3
# Generated by CMake: run hex_llm_bench and translate *known* skel/CDSP
# unavailability into exit 77. Every other failure keeps its exit code so a
# real regression cannot masquerade as a hardware skip.
import os
import subprocess
import sys

proc = subprocess.run(sys.argv[1:], capture_output=True, text=True)
sys.stdout.write(proc.stdout or "")
sys.stderr.write(proc.stderr or "")
if proc.returncode == 0:
    sys.exit(0)

detail = (proc.stdout or "") + (proc.stderr or "")
known = (
    "0x8000054d",
    "open hexrt_skel failed",
    "dlopen libcdsprpc",
    "hexrt_cdsp_open",
)
if any(sig in detail for sig in known):
    if os.environ.get("HEXRT_HIL_STRICT"):
        print(
            f"FAIL: hex_llm_bench exited {proc.returncode} (skel/CDSP unavailable)",
            file=sys.stderr,
        )
        sys.exit(1)
    print(
        f"SKIP: hex_llm_bench exited {proc.returncode} (skel/CDSP unavailable)",
        file=sys.stderr,
    )
    sys.exit(77)
sys.exit(proc.returncode)
]=])
    hexrt_add_test(test_llm_bench COMMAND ${HEXRT_PYTHON} "${HEXRT_LLM_BENCH_PY}" "$<TARGET_FILE:hex_llm_bench>" LABELS "hil;bench")
endif()

if(TARGET test_hex_llm)
    hexrt_add_test(test_hex_llm COMMAND test_hex_llm LABELS "hil")
endif()

if(TARGET hex-llm AND EXISTS "${CMAKE_SOURCE_DIR}/tools/hex-llm-pack.py")
    hexrt_add_test(test_hex_llm_e2e
        COMMAND ${HEXRT_PYTHON} "${CMAKE_SOURCE_DIR}/tests/test_hex_llm_e2e.py"
                --hex-llm "$<TARGET_FILE:hex-llm>"
        LABELS "hil")
endif()

if(EXISTS "${CMAKE_SOURCE_DIR}/tests/test_qnn_runtime.py")
    hexrt_add_test(test_qnn_runtime
        COMMAND ${HEXRT_PYTHON} "${CMAKE_SOURCE_DIR}/tests/test_qnn_runtime.py"
        LABELS "hil")
endif()

if(TARGET hex-asr-daemon AND EXISTS "${CMAKE_SOURCE_DIR}/models/ggml-parakeet-tdt-0.6b-v3-q4_0.bin")
    hexrt_add_test(test_parakeet_htp_asr
        COMMAND hex-asr-daemon --selftest "${CMAKE_SOURCE_DIR}/third_party/whisper.cpp/samples/jfk.wav"
        LABELS "hil")
endif()

if(TARGET hex-asr-daemon AND EXISTS "${CMAKE_SOURCE_DIR}/models/kokoro/kokoro_gen_body_t128_w8a8_post16.onnx")
    hexrt_add_test(test_voice_stack
        COMMAND ${HEXRT_PYTHON} "${CMAKE_SOURCE_DIR}/tests/test_voice_stack.py"
        LABELS "hil")
endif()
