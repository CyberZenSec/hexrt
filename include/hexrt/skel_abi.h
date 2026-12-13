#ifndef HEXRT_SKEL_ABI_H
#define HEXRT_SKEL_ABI_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * FastRPC custom bare-metal Hexagon v73 skel ABI ("libhexrt_skel.so").
 *
 * URI: "file:///libhexrt_skel.so?hexrt_skel_handle_invoke&_modver=1.0&_dom=cdsp"
 * Requires unsigned PD enabled via remote_session_control(DSPRPC_CONTROL_UNSIGNED_MODULE).
 */

#define HEXRT_SKEL_URI "file:///libhexrt_skel.so?hexrt_skel_handle_invoke&_modver=1.0&_dom=cdsp"

enum hexrt_skel_method {
    HEXRT_METHOD_OPEN        = 0, /* FastRPC remote_handle64_open  */
    HEXRT_METHOD_CLOSE       = 1, /* FastRPC remote_handle64_close */
    HEXRT_METHOD_HWINFO      = 2, /* Query live HVX/VTCM/threads & warm up clocks */
    HEXRT_METHOD_CONV3X3_U8  = 3, /* HVX 128B + VTCM multi-pass 3x3 INT8 Conv+ReLU */
    HEXRT_METHOD_LUT_GEMV_2B = 4, /* HVX 128B + VTCM 2-bit / 1.58-bit vlut16 GEMV */
    HEXRT_METHOD_MEGAKERNEL  = 5, /* 1-kick persistent bytecode dispatcher in VTCM */
};

typedef struct hexrt_skel_hwinfo {
    uint32_t hw_threads;
    uint32_t hvx_units_128b;
    uint32_t vtcm_total_bytes;
    uint32_t vtcm_acquired_bytes;
    uint64_t qtimer_us;
    uint32_t arch_version;
    uint32_t reserved;
} hexrt_skel_hwinfo_t;

typedef struct hexrt_conv3x3_params {
    uint32_t width;      /* Must be multiple of 128 (or padded stride) */
    uint32_t height;
    uint32_t passes;     /* Number of fused passes executed inside VTCM (zero DRAM spill!) */
    uint32_t shift;      /* Arithmetic right shift before saturating ReLU to uint8 */
    int32_t  bias;       /* Added before shift */
    int8_t   kernel[9];  /* Row-major 3x3 signed int8 kernel */
    int8_t   _pad[3];
    uint32_t use_vtcm;   /* 1 = tile & ping-pong inside 8 MiB VTCM; 0 = direct DRAM */
    uint32_t n_threads;  /* 1..4 HVX hardware threads */
} hexrt_conv3x3_params_t;

typedef struct hexrt_conv3x3_stats {
    uint64_t dsp_compute_us;
    uint64_t vtcm_copy_us;
    uint32_t tile_rows;
    uint32_t vtcm_used_bytes;
} hexrt_conv3x3_stats_t;

/*
 * 2-bit / 1.58-bit Ternary LUT-GEMV (T-MAC / BitNet b1.58 style)
 *
 * Weight encoding (2 bits per weight, 4 weights per byte):
 *   code 0 ->  0
 *   code 1 -> +1
 *   code 2 -> -1
 *   code 3 -> +2  (or unused for pure 1.58-bit ternary {-1, 0, +1})
 *
 * Weight layout (HVX 128-byte coalesced column-major blocks):
 *   N must be a multiple of 128, K must be a multiple of 4.
 *   For output-row block nb in [0 .. N/128 - 1]:
 *     For k-group kg in [0 .. K/4 - 1]:
 *       byte at offset (nb * (K/4) + kg) * 128 + lane  (lane = 0..127 -> row nb*128 + lane)
 *       packs 4 weights at k = 4*kg + {0, 1, 2, 3}:
 *         bits [1:0] = w(k+0)
 *         bits [3:2] = w(k+1)
 *         bits [5:4] = w(k+2)
 *         bits [7:6] = w(k+3)
 */
typedef struct hexrt_lut_gemv_params {
    uint32_t N;          /* Output rows (multiple of 128) */
    uint32_t K;          /* Input cols (multiple of 4)    */
    uint32_t n_threads;  /* 1..4 HVX hardware threads     */
    uint32_t iters;      /* Repeat count on-DSP for pure kernel timing */
} hexrt_lut_gemv_params_t;

typedef struct hexrt_lut_gemv_stats {
    uint64_t dsp_lut_build_us;
    uint64_t dsp_gemv_us;
    uint32_t vtcm_lut_bytes;
    uint32_t threads_used;
} hexrt_lut_gemv_stats_t;

/* 1-Kick Persistent Bytecode Mega-Kernel ops */
enum hexrt_mega_opcode {
    HEXRT_MEGA_NOP       = 0,
    HEXRT_MEGA_CONV3X3   = 1, /* Runs 1 pass of 3x3 HVX conv on VTCM ping-pong buffers */
    HEXRT_MEGA_ADD_BIAS  = 2, /* Adds signed int8 delta across VTCM image buffer       */
    HEXRT_MEGA_FLIP_BUFS = 3, /* Swaps ping-pong VTCM buffer pointers                  */
};

typedef struct hexrt_mega_op {
    uint32_t opcode;
    int32_t  arg0;       /* bias or delta */
    uint32_t arg1;       /* shift */
    int8_t   kernel[9];  /* 3x3 kernel for CONV3X3 */
    int8_t   _pad[3];
} hexrt_mega_op_t;

typedef struct hexrt_mega_header {
    uint32_t width;
    uint32_t height;
    uint32_t num_ops;
    uint32_t n_threads;
} hexrt_mega_header_t;

typedef struct hexrt_mega_stats {
    uint64_t dsp_total_us;
    uint32_t ops_executed;
    uint32_t reserved;
} hexrt_mega_stats_t;

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_SKEL_ABI_H */
