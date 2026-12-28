/*
 * hexrt_llm_skel.c — Bare-Metal Qualcomm Hexagon v73 HVX 128B 1.58-Bit / 2-Bit LLM Skel
 *
 * Pure bare-metal Hexagon v73 DSP runtime (ZERO QAIRT dependency):
 *   - Compiled natively on ARM64 Linux via LLVM 22 hexagon-clang (-mv73 -mhvx=v73 -mhvx-length=128B)
 *   - Persistent zero-copy multi-bank DMA-BUF mapping via HAP_mmap (each chunk <= 128 MiB)
 *   - Persistent 4-thread QuRT HVX 128B worker pool (sub-microsecond atomic spin barriers +
 *     qurt_futex sleep when idle -> ~24 mW idle power)
 *   - 1-kick full-model Transformer forward pass directly inside 8 MiB VTCM + HVX:
 *       * HVX RMSNorm (+ BitNet b1.58 SubLN & optional QK-norm)
 *       * Fused HVX AbsMax INT8 quantization + 4-thread HVX-vectorized VTCM vlut16 LUT build
 *       * 4-thread 2-block-unrolled HVX vlut16 1.58-bit/2-bit GEMV with L2 prefetch,
 *         fused HVX int32->fp32 deinterleave, per-row scale, optional bias & residual add
 *       * HVX RoPE (both NeoX half-split and Normal interleaved modes)
 *       * 4-thread HVX GQA Attention over persistent shuffled-FP16 DMA-BUF KV cache
 *       * 4-thread HVX ReLU^2-GLU (BitNet b1.58-2B-4T) and SwiGLU (Llama/Qwen)
 *       * 4-thread HVX Q8_0 vrmpy GEMV for sharded lm_head + live argmax
 */

#include <stdint.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>

#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <remote.h>
#include <HAP_compute_res.h>
#include <HAP_mem.h>
#include <HAP_power.h>
#include <HAP_perf.h>
#include <qurt.h>
#include <qurt_futex.h>
#include <qurt_hvx.h>
#include <qurt_memory.h>
#include <qurt_thread.h>
#include <hexagon_types.h>
#include <hexagon_protos.h>
#include <hvx_hexagon_protos.h>

#include "hexrt/llm_abi.h"

#define VLEN            128u
#define VLEN_F32        32u
#define VLEN_F16        64u
#define MAX_WORKERS     4u
#define WORKER_STACK_SZ 32768u

/* ============================================================================
 * Low-Level Hexagon v73 Hardware Utilities
 * ============================================================================ */

static inline uint64_t qtimer_us(void) {
    unsigned long long ticks;
    asm volatile(" %0 = c31:30 " : "=r"(ticks));
    return (uint64_t)(ticks * 10ull / 192ull);
}

/* Hexagon v73 16-byte 1D User-DMA hardware descriptor (DDR -> VTCM SRAM async streaming) */
typedef struct hex_dma_desc_1d {
    void    *next;
    uint32_t size:24;
    uint32_t desc_size:2;
    uint32_t dst_comp:1;
    uint32_t src_comp:1;
    uint32_t dst_bypass:1;
    uint32_t src_bypass:1;
    uint32_t order:1;
    uint32_t done:1;
    uint32_t src;
    uint32_t dst;
} hex_dma_desc_1d_t;

static inline void hex_dmstart(volatile hex_dma_desc_1d_t *desc, void *dst, const void *src, uint32_t nbytes) {
    desc->next       = NULL;
    desc->size       = nbytes;
    desc->desc_size  = 0; /* 1D mode */
    desc->dst_comp   = 0;
    desc->src_comp   = 0;
    desc->dst_bypass = 1; /* VTCM target */
    desc->src_bypass = 1; /* Bypass L2 cache on DDR read */
    desc->order      = 0;
    desc->done       = 0;
    desc->src        = (uint32_t)(uintptr_t)src;
    desc->dst        = (uint32_t)(uintptr_t)dst;
    asm volatile(" release(%0):at" : : "r"(desc) : "memory");
    asm volatile(" dmstart(%0)"    : : "r"(desc) : "memory");
}

static inline void hex_dmwait(void) {
    unsigned int ret = 0;
    asm volatile(" %0 = dmwait" : "=r"(ret) : : "memory");
    (void)ret;
}

static inline void hex_pause(void) {
    asm volatile(" pause(#32)\n");
}

static inline void hex_pause_idle(void) {
    asm volatile(" pause(#255)\n");
}

static inline void hex_l2fetch(const void *p, uint32_t width, uint32_t stride, uint32_t height) {
    if (width == 0 || height == 0) return;
    if (width > 65535u) width = 65535u;
    if (stride > 65535u) stride = 65535u;
    if (height > 65535u) height = 65535u;
    uint64_t control = Q6_P_combine_RR((int32_t)stride, Q6_R_combine_RlRl((int32_t)width, (int32_t)height));
    Q6_l2fetch_AP((void *)p, control);
}

static inline void hex_l2fetch_bytes(const void *p, size_t nbytes) {
    if (nbytes == 0) return;
    if (nbytes < 16384u) {
        hex_l2fetch(p, (uint32_t)nbytes, (uint32_t)nbytes, 1u);
    } else {
        uint32_t h = (uint32_t)((nbytes + 16383u) >> 14);
        hex_l2fetch(p, 16384u, 16384u, h);
    }
}

static inline void hex_cache_clean(void *addr, size_t size) {
    if (!addr || size == 0) return;
    uintptr_t s = ((uintptr_t)addr) & ~(uintptr_t)63u;
    uintptr_t e = (((uintptr_t)addr) + size + 63u) & ~(uintptr_t)63u;
    for (uintptr_t p = s; p < e; p += 64u) {
        Q6_dccleaninva_A((void *)p);
    }
    asm volatile(" syncht\n" : : : "memory");
}

static inline uint32_t f32_to_u32(float f) {
    union { float f; uint32_t u; } v;
    v.f = f;
    return v.u;
}

static inline float u32_to_f32(uint32_t u) {
    union { uint32_t u; float f; } v;
    v.u = u;
    return v.f;
}

/* Exact IEEE-754 1/sqrt(x) via Quake seed + 4 Newton-Raphson iterations (zero libm dep) */
static inline float fast_rsqrtf(float x) {
    if (x <= 0.0f) return 0.0f;
    uint32_t i = f32_to_u32(x);
    float y = u32_to_f32(0x5f375a86u - (i >> 1));
    float halfx = 0.5f * x;
    for (int it = 0; it < 4; it++) {
        y = y * (1.5f - halfx * y * y);
    }
    return y;
}

/* Exact scalar expf (matches HVX hvx_exp_f32, rel err < 1e-6, zero libm dep) */
static inline float fast_expf(float x) {
    if (x > 88.0f) x = 88.0f;
    if (x < -88.0f) x = -88.0f;
    float z = x * 1.4426950408889634f;
    int32_t k = (int32_t)z;
    if ((float)k > z) k--;
    float r = x - (float)k * 0.6931471805599453f;
    float p = 1.0f / 720.0f;
    p = p * r + (1.0f / 120.0f);
    p = p * r + (1.0f / 24.0f);
    p = p * r + (1.0f / 6.0f);
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    int32_t kb = k + 127;
    if (kb < 1) kb = 1;
    return p * u32_to_f32((uint32_t)kb << 23);
}

/* Exact IEEE-754 binary16 -> binary32 without __extendhfsf2 */
static inline float fast_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    if (exp == 0) {
        if (mant == 0) return u32_to_f32(sign);
        while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
        exp++;
        mant &= ~0x0400u;
    } else if (exp == 31) {
        return u32_to_f32(sign | 0x7F800000u | (mant << 13));
    }
    return u32_to_f32(sign | ((exp + 112u) << 23) | (mant << 13));
}

static inline HVX_Vector vsplat_f32(float f) {
    return Q6_V_vsplat_R((int32_t)f32_to_u32(f));
}

static inline HVX_Vector hvx_abs_f32(HVX_Vector v) {
    return Q6_V_vand_VV(v, Q6_V_vsplat_R(0x7FFFFFFF));
}

static inline HVX_Vector v_f32_to_qf32(HVX_Vector v_sf) {
    return Q6_Vqf32_vadd_VsfVsf(v_sf, Q6_V_vzero());
}

static inline float hvx_hsum_qf32(HVX_Vector q) {
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 64));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 32));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 16));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 8));
    q = Q6_Vqf32_vadd_Vqf32Vqf32(q, Q6_V_vror_VR(q, 4));
    return u32_to_f32((uint32_t)Q6_R_vextract_VR(Q6_Vsf_equals_Vqf32(q), 0));
}

static inline float hvx_hmax_f32(HVX_Vector v_sf) {
    HVX_Vector s = Q6_Vsf_vmax_VsfVsf(v_sf, Q6_V_vror_VR(v_sf, 64));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s, 4));
    return u32_to_f32((uint32_t)Q6_R_vextract_VR(s, 0));
}

/* Round-to-nearest float32 vector -> int32 vector */
static inline HVX_Vector hvx_round_f32_to_i32(HVX_Vector v_sf) {
    const HVX_Vector v_sign = Q6_V_vand_VV(v_sf, Q6_V_vsplat_R((int32_t)0x80000000u));
    const HVX_Vector v_half = Q6_V_vor_VV(Q6_V_vsplat_R(0x3F000000), v_sign);
    return Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_sf, v_half)));
}

/* Fast accurate HVX exp(x) for 32 float32 lanes (7-term Taylor after range reduction, rel err < 1e-6) */
static inline HVX_Vector hvx_floor_f32_i32(HVX_Vector x_sf, HVX_Vector *out_floor_sf) {
    /* For |x| < 128 (already clamped to [-88, 88]), use integer truncation + adjust for negatives */
    HVX_Vector trunc_i32 = Q6_Vw_equals_Vsf(x_sf);
    HVX_Vector trunc_sf  = Q6_Vsf_equals_Vw(trunc_i32);
    /* If trunc_sf > x_sf (happens for negative non-integers), subtract 1 */
    HVX_VectorPred gt = Q6_Q_vcmp_gt_VsfVsf(trunc_sf, x_sf);
    HVX_Vector one_i  = Q6_V_vsplat_R(1);
    HVX_Vector fl_i32 = Q6_V_vmux_QVV(gt, Q6_Vw_vsub_VwVw(trunc_i32, one_i), trunc_i32);
    *out_floor_sf     = Q6_Vsf_equals_Vw(fl_i32);
    return fl_i32;
}

static inline HVX_Vector hvx_exp_f32(HVX_Vector x_in) {
    const HVX_Vector v_hi = vsplat_f32(88.0f);
    const HVX_Vector v_lo = vsplat_f32(-88.0f);
    HVX_Vector x = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, x_in));

    const HVX_Vector v_log2e = vsplat_f32(1.4426950408889634f);
    const HVX_Vector v_ln2   = vsplat_f32(0.6931471805599453f);

    HVX_Vector z = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, v_log2e));
    HVX_Vector f_sf;
    HVX_Vector k_i32 = hvx_floor_f32_i32(z, &f_sf);

    /* r = x - f * ln(2), |r| <= ln(2) */
    HVX_Vector fln2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f_sf, v_ln2));
    HVX_Vector r    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(x, fln2));

    /* Horner evaluation of 1 + r + r^2/2 + r^3/6 + r^4/24 + r^5/120 + r^6/720 */
    HVX_Vector p = vsplat_f32(1.0f / 720.0f);
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), vsplat_f32(1.0f / 120.0f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), vsplat_f32(1.0f / 24.0f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), vsplat_f32(1.0f / 6.0f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), vsplat_f32(0.5f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), vsplat_f32(1.0f)));
    p = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p, r), vsplat_f32(1.0f)));

    /* Multiply by 2^k via IEEE-754 exponent shift (clamp k >= -126) */
    HVX_Vector k_bias = Q6_Vw_vadd_VwVw(k_i32, Q6_V_vsplat_R(127));
    k_bias = Q6_Vw_vmax_VwVw(k_bias, Q6_V_vsplat_R(1));
    HVX_Vector pow2k = Q6_Vw_vasl_VwR(k_bias, 23);
    return Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p, pow2k));
}

/* Fast accurate HVX reciprocal 1/x for positive x > 0 (bit-hack seed + 3 Newton-Raphson steps) */
static inline HVX_Vector hvx_rcp_pos_f32(HVX_Vector x) {
    /* Initial IEEE-754 seed: 0x7EF127EA - x_bits (~3% rel err) */
    HVX_Vector y = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(0x7EF127EA), x);
    const HVX_Vector v_two = vsplat_f32(2.0f);
    for (int it = 0; it < 3; it++) {
        HVX_Vector xy = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(x, y));
        HVX_Vector t  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(v_two, xy));
        y = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(y, t));
    }
    return y;
}

/* ============================================================================
 * Persistent 4-Thread QuRT HVX 128B Worker Pool
 * ============================================================================ */

typedef void (*pool_fn_t)(uint32_t tid, uint32_t n_threads, void *arg);

struct llm_pool;
typedef struct llm_worker_slot {
    struct llm_pool *pool;
    uint32_t         tid;
} llm_worker_slot_t;

typedef struct llm_pool {
    pool_fn_t         fn;
    void             *arg;
    atomic_uint       seqn;
    atomic_uint       active;
    atomic_bool       killed;
    atomic_uint       barrier __attribute__((aligned(64)));
    uint32_t          last_seqn;
    uint32_t          n_threads;
    uint32_t          n_workers;
    qurt_thread_t     threads[MAX_WORKERS];
    void             *stacks[MAX_WORKERS];
    llm_worker_slot_t slots[MAX_WORKERS];
} llm_pool_t;

static void llm_worker_entry(void *ctx) {
    llm_worker_slot_t *slot = (llm_worker_slot_t *)ctx;
    llm_pool_t *p = slot->pool;
    const uint32_t tid = slot->tid;
    unsigned int prev_seqn = 0;
    int hvx_locked = 0;

    while (!atomic_load_explicit(&p->killed, memory_order_acquire)) {
        unsigned int seqn = atomic_load_explicit(&p->seqn, memory_order_acquire);
        if (seqn == prev_seqn) {
            if (atomic_load_explicit(&p->active, memory_order_relaxed)) {
                if (!hvx_locked) {
                    qurt_hvx_lock(QURT_HVX_MODE_128B);
                    hvx_locked = 1;
                }
                hex_pause_idle();
            } else {
                if (hvx_locked) {
                    qurt_hvx_unlock();
                    hvx_locked = 0;
                }
                qurt_futex_wait((void *)&p->active, 0);
            }
            continue;
        }

        if (!hvx_locked) {
            qurt_hvx_lock(QURT_HVX_MODE_128B);
            hvx_locked = 1;
        }

        prev_seqn = seqn;
        uint32_t n = seqn & 0xffu;
        if (tid < n) {
            p->fn(tid, n, p->arg);
        }
        atomic_fetch_sub_explicit(&p->barrier, 1, memory_order_release);
    }

    if (hvx_locked) {
        qurt_hvx_unlock();
    }
}

static int llm_pool_init(llm_pool_t *p, uint32_t n_threads) {
    memset(p, 0, sizeof(*p));
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_WORKERS) n_threads = MAX_WORKERS;
    p->n_threads = n_threads;
    p->n_workers = n_threads - 1;
    atomic_init(&p->seqn, 0);
    atomic_init(&p->active, 0);
    atomic_init(&p->killed, false);
    atomic_init(&p->barrier, 0);

    int prio = qurt_thread_get_priority(qurt_thread_get_id());
    if (prio < 1) prio = 1;
    if (prio > 250) prio = 250;

    for (uint32_t i = 0; i < p->n_workers; i++) {
        p->stacks[i] = memalign(128, WORKER_STACK_SZ);
        if (!p->stacks[i]) return AEE_ENOMEMORY;
        p->slots[i].pool = p;
        p->slots[i].tid  = i + 1;

        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, p->stacks[i]);
        qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_SZ);
        qurt_thread_attr_set_priority(&attr, prio);
        qurt_thread_attr_set_name(&attr, "hllm-w");
        if (qurt_thread_create(&p->threads[i], &attr, llm_worker_entry, &p->slots[i]) != 0) {
            free(p->stacks[i]);
            p->stacks[i] = NULL;
            p->n_workers = i;
            p->n_threads = i + 1;
            break;
        }
    }
    return AEE_SUCCESS;
}

static void llm_pool_destroy(llm_pool_t *p) {
    atomic_store_explicit(&p->killed, true, memory_order_release);
    atomic_store_explicit(&p->active, 1, memory_order_release);
    if (p->n_workers > 0) {
        qurt_futex_wake((void *)&p->active, p->n_workers);
    }
    for (uint32_t i = 0; i < p->n_workers; i++) {
        if (p->threads[i]) {
            int st = 0;
            qurt_thread_join(p->threads[i], &st);
            p->threads[i] = 0;
        }
        if (p->stacks[i]) {
            free(p->stacks[i]);
            p->stacks[i] = NULL;
        }
    }
}

static inline void llm_pool_begin(llm_pool_t *p) {
    if (!atomic_load_explicit(&p->active, memory_order_relaxed)) {
        atomic_store_explicit(&p->active, 1, memory_order_release);
        if (p->n_workers > 0) {
            qurt_futex_wake((void *)&p->active, p->n_workers);
        }
    }
    qurt_hvx_lock(QURT_HVX_MODE_128B);
}

static inline void llm_pool_end(llm_pool_t *p) {
    qurt_hvx_unlock();
    atomic_store_explicit(&p->active, 0, memory_order_release);
}

static inline void llm_pool_run(llm_pool_t *p, pool_fn_t fn, void *arg, uint32_t n) {
    if (n <= 1 || p->n_workers == 0) {
        fn(0, 1, arg);
        return;
    }
    if (n > p->n_threads) n = p->n_threads;

    p->fn  = fn;
    p->arg = arg;
    atomic_store_explicit(&p->barrier, p->n_workers, memory_order_relaxed);
    atomic_store_explicit(&p->seqn, (++p->last_seqn << 8) | (n & 0xffu), memory_order_release);

    /* Main thread executes tid=0 */
    fn(0, n, arg);

    while (atomic_load_explicit(&p->barrier, memory_order_relaxed) > 0) {
        hex_pause();
    }
    atomic_thread_fence(memory_order_acquire);
}

/* ============================================================================
 * DSP Session Context, Bank Registry & Resolved Model State
 * ============================================================================ */

typedef struct dsp_bank {
    int32_t  fd;
    uint32_t size;
    uint8_t *va;
    int      in_use;
} dsp_bank_t;

typedef struct resolved_layer {
    const float   *attn_norm;
    const float   *attn_sub_norm;
    const float   *ffn_norm;
    const float   *ffn_sub_norm;
    const uint8_t *wq;
    const float   *sq;
    const uint8_t *wk;
    const float   *sk;
    const uint8_t *wv;
    const float   *sv;
    const uint8_t *wo;
    const float   *so;
    const uint8_t *wgate;
    const float   *sgate;
    const uint8_t *wup;
    const float   *sup;
    const uint8_t *wdown;
    const float   *sdown;
    const float   *bq;
    const float   *bk;
    const float   *bv;
    const float   *q_norm;
    const float   *k_norm;
    uint16_t      *k_cache;
    uint16_t      *v_cache;
} resolved_layer_t;

typedef struct hexrt_llm_ctx {
    uint32_t   vtcm_rctx;
    void      *vtcm_ptr;
    uint32_t   vtcm_total;
    uint32_t   vtcm_acquired;
    uint32_t   hw_threads;
    uint32_t   hvx_units_128b;
    int        power_voted;
    int        has_hmx;
    int        hmx_powered;

    llm_pool_t pool;
    dsp_bank_t banks[HEXRT_LLM_MAX_BANKS];

    /* Resolved model state */
    int                   model_ready;
    hexrt_llm_model_cfg_t cfg;
    resolved_layer_t      layers[HEXRT_LLM_MAX_LAYERS];

    const uint8_t *tok_embd_ptr[HEXRT_LLM_MAX_EMBD_SHARDS];
    const float   *tok_embd_s_ptr[HEXRT_LLM_MAX_EMBD_SHARDS];
    const int8_t  *lm_head_ptr[HEXRT_LLM_MAX_EMBD_SHARDS];
    const float   *lm_head_s_ptr[HEXRT_LLM_MAX_EMBD_SHARDS];
    const float   *output_norm;
    float         *logits_out;
    float         *hidden_out;
    const float   *rope_cos_sin;

    /* Scratch buffers (vector-only buffers live in VTCM; scalar-accessed buffers
     * act_i8, attn_scores, and attn_probs_f16 live in L1D/L2-cached heap!) */
    uint8_t       *scratch_heap;
    size_t         scratch_size;
    uint8_t       *cached_scratch;
    int16_t       *vtcm_luts;    /* (max_k / 2) * 64 int16 */
    float         *x;            /* [d_model] */
    float         *x_norm;       /* [d_model] */
    float         *q;            /* [n_heads * head_dim] */
    float         *k;            /* [n_kv_heads * head_dim] */
    float         *v;            /* [n_kv_heads * head_dim] */
    float         *attn_out;     /* [n_heads * head_dim] */
    float         *gate;         /* [d_ff] */
    float         *up;           /* [d_ff] */
    int8_t        *act_i8;       /* [MAX_BATCH_M * max_k] in L1D-cached heap */
    float         *q4_act_scales;/* [MAX_BATCH_M * (max_k/32)] Q8_0 block scales */
    int32_t       *q4_neg8_sum;  /* [MAX_BATCH_M * (max_k/32)] -8 * sum(a_block) */
    float         *attn_scores;  /* [MAX_WORKERS * 4 * max_seq] in L1D/L2-cached heap */
    uint16_t      *attn_probs16; /* [MAX_WORKERS * 4 * max_seq] in L1D/L2-cached heap */

    /* Per-thread double-buffered VTCM User-DMA staging buffers (DDR -> VTCM async!)
     * Descriptors live in L2-cached heap (one 64B line per slot) so release():at works cleanly! */
    uint8_t           *dma_buf[MAX_WORKERS][2];
    uint8_t           *dma_desc_mem;
    hex_dma_desc_1d_t *dma_desc[MAX_WORKERS][2];
    size_t             dma_slot_bytes;
    uint32_t           batch_max_m; /* Largest HVX vrmpy prefill batch size (32..2) */
    uint32_t           hmx_max_m;   /* Largest HMX W8A8 prefill batch size (64..4) */
} hexrt_llm_ctx_t;

static void dsp_power_up(hexrt_llm_ctx_t *ctx) {
    if (ctx->power_voted) return;

    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_set((void *)ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable           = TRUE;
    req.dcvs_v3.dcvs_enable               = FALSE;
    req.dcvs_v3.set_bus_params            = TRUE;
    req.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params           = TRUE;
    req.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable         = TRUE;
    req.dcvs_v3.sleep_disable             = TRUE;
    req.dcvs_v3.set_latency               = TRUE;
    req.dcvs_v3.latency                   = 2;
    HAP_power_set((void *)ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set((void *)ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HMX;
    req.hmx.power_up = TRUE;
    if (HAP_power_set((void *)ctx, &req) == AEE_SUCCESS) {
        ctx->hmx_powered = 1;
    }

    ctx->power_voted = 1;
}

static void dsp_power_down(hexrt_llm_ctx_t *ctx) {
    if (!ctx->power_voted) return;

    HAP_power_request_t req;
    if (ctx->hmx_powered) {
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_HMX;
        req.hmx.power_up = FALSE;
        HAP_power_set((void *)ctx, &req);
        ctx->hmx_powered = 0;
    }
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = FALSE;
    HAP_power_set((void *)ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable           = TRUE;
    req.dcvs_v3.dcvs_enable               = TRUE;
    req.dcvs_v3.set_bus_params            = TRUE;
    req.dcvs_v3.bus_params.min_corner     = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.bus_params.max_corner     = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.bus_params.target_corner  = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.set_core_params           = TRUE;
    req.dcvs_v3.core_params.min_corner    = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.core_params.max_corner    = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.core_params.target_corner = HAP_DCVS_VCORNER_DISABLE;
    req.dcvs_v3.set_sleep_disable         = TRUE;
    req.dcvs_v3.sleep_disable             = FALSE;
    req.dcvs_v3.set_latency               = TRUE;
    req.dcvs_v3.latency                   = 0;
    HAP_power_set((void *)ctx, &req);

    ctx->power_voted = 0;
}

static void dsp_acquire_vtcm(hexrt_llm_ctx_t *ctx) {
    if (ctx->vtcm_ptr) return;

    unsigned int total_sz = 0, avail_sz = 0;
    compute_res_vtcm_page_t total_layout, avail_layout;
    memset(&total_layout, 0, sizeof(total_layout));
    memset(&avail_layout, 0, sizeof(avail_layout));

    if (HAP_compute_res_query_VTCM(0, &total_sz, &total_layout, &avail_sz, &avail_layout) == 0) {
        ctx->vtcm_total = total_sz;
    } else {
        ctx->vtcm_total = 8u * 1024u * 1024u;
    }

    /* Request up to 8 MiB VTCM + HMX: prefer single-page TLB mapping (like Qualcomm HTP)
     * for zero HMX page-crossing risk, with fast fallback to best-fit pages & VTCM-only. */
    unsigned int want = (ctx->vtcm_total > 8u * 1024u * 1024u) ? (8u * 1024u * 1024u) : ctx->vtcm_total;
    unsigned int min_sz = (want >= 4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : (want / 2u);
    compute_res_attr_t attr;
    uint32_t rctx = 0;
    int got_hmx = 0;

    if (ctx->hmx_powered) {
        /* 1. Single-page 8 MiB VTCM + HMX (fastest TLB, zero HMX page crossings) */
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_serialize(&attr, 0);
        HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, want, want);
        HAP_compute_res_attr_set_hmx_param(&attr, 1);
        rctx = HAP_compute_res_acquire(&attr, 100000u);
        if (rctx != 0) {
            got_hmx = 1;
        } else {
            /* 2. Multi-page (>= 4 MiB) VTCM + HMX */
            HAP_compute_res_attr_init(&attr);
            HAP_compute_res_attr_set_serialize(&attr, 0);
            HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, 0, min_sz);
            HAP_compute_res_attr_set_hmx_param(&attr, 1);
            rctx = HAP_compute_res_acquire(&attr, 500000u);
            if (rctx != 0) got_hmx = 1;
        }
    }
    if (rctx == 0) {
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_serialize(&attr, 0);
        HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, 0, min_sz);
        rctx = HAP_compute_res_acquire(&attr, 500000u);
    }
    if (rctx == 0) {
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_serialize(&attr, 0);
        HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, 0, 1024u * 1024u);
        rctx = HAP_compute_res_acquire(&attr, 500000u);
    }
    if (rctx != 0) {
        void *vptr = NULL;
        unsigned int got = 0;
        if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vptr, &got) == 0 && vptr != NULL) {
            ctx->vtcm_rctx     = rctx;
            ctx->vtcm_ptr      = vptr;
            ctx->vtcm_acquired = got;
            ctx->has_hmx       = got_hmx;
        } else {
            HAP_compute_res_release(rctx);
        }
    }
}

static void *resolve_ref(const hexrt_llm_ctx_t *ctx, hexrt_llm_buf_ref_t ref, size_t need_bytes, int optional) {
    if (ref.bank_id == HEXRT_LLM_BUF_NONE) {
        return optional ? NULL : (void *)(uintptr_t)1; /* sentinel error if required */
    }
    if (ref.bank_id >= HEXRT_LLM_MAX_BANKS || !ctx->banks[ref.bank_id].in_use) {
        return (void *)(uintptr_t)1;
    }
    const dsp_bank_t *b = &ctx->banks[ref.bank_id];
    if ((size_t)ref.offset + need_bytes > (size_t)b->size) {
        return (void *)(uintptr_t)1;
    }
    return (void *)(b->va + ref.offset);
}

static int ref_invalid(const void *p) {
    return p == (const void *)(uintptr_t)1;
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 1: RMSNorm (+ Fused AbsMax)
 * ============================================================================ */

__attribute__((noinline))
static float hvx_rmsnorm_f32(
    const float * restrict x,
    const float * restrict w,
    float       * restrict y,
    uint32_t dim,
    float    eps)
{
    /* Prefetch DDR norm weights while Pass 1 sums squares from VTCM! */
    hex_l2fetch_bytes(w, (size_t)dim * sizeof(float));

    const HVX_Vector *vx = (const HVX_Vector *)x;
    const HVX_Vector *vw = (const HVX_Vector *)w;
    HVX_Vector       *vy = (HVX_Vector *)y;
    const uint32_t nvec  = dim / VLEN_F32;

    HVX_Vector sum_qf = Q6_V_vzero();
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector a = vx[i];
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(a, a));
    }

    float ss = hvx_hsum_qf32(sum_qf);
    float inv_rms = fast_rsqrtf(ss / (float)dim + eps);
    HVX_Vector v_inv = vsplat_f32(inv_rms);
    HVX_Vector v_max = Q6_V_vzero();

    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector scaled = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[i], v_inv));
        HVX_Vector out    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(scaled, vw[i]));
        vy[i] = out;
        v_max = Q6_Vsf_vmax_VsfVsf(v_max, hvx_abs_f32(out));
    }

    return hvx_hmax_f32(v_max);
}

static float hvx_absmax_f32(const float * restrict x, uint32_t dim) {
    const HVX_Vector *vx = (const HVX_Vector *)x;
    const uint32_t nvec  = dim / VLEN_F32;
    HVX_Vector v_max = Q6_V_vzero();
    for (uint32_t i = 0; i < nvec; i++) {
        v_max = Q6_Vsf_vmax_VsfVsf(v_max, hvx_abs_f32(vx[i]));
    }
    return hvx_hmax_f32(v_max);
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 2: AbsMax INT8 Quantization + 4-Thread HVX VTCM LUT Build
 * ============================================================================ */

static float hvx_quant_act_i8_sum(
    const float * restrict x,
    int8_t      * restrict q_out,
    uint32_t K,
    float    precomputed_max,
    int32_t *out_sum)
{
    float max_abs = (precomputed_max >= 0.0f) ? precomputed_max : hvx_absmax_f32(x, K);
    float gamma   = (max_abs > 1e-5f) ? max_abs : 1e-5f;
    float inv_s   = 127.0f / gamma;
    float act_s   = gamma / 127.0f;

    const HVX_Vector v_invs = vsplat_f32(inv_s);
    const HVX_Vector v_lo   = vsplat_f32(-127.0f);
    const HVX_Vector v_hi   = vsplat_f32(127.0f);
    const HVX_Vector v_ones = Q6_Vb_vsplat_R(1);
    const HVX_Vector *vx    = (const HVX_Vector *)x;
    HVX_Vector       *vq    = (HVX_Vector *)q_out;
    const uint32_t n128     = K / 128u;
    HVX_Vector v_sum        = Q6_V_vzero();

    for (uint32_t b = 0; b < n128; b++) {
        HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[4 * b + 0], v_invs));
        HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[4 * b + 1], v_invs));
        HVX_Vector f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[4 * b + 2], v_invs));
        HVX_Vector f3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[4 * b + 3], v_invs));

        f0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f0));
        f1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f1));
        f2 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f2));
        f3 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f3));

        HVX_Vector w0 = hvx_round_f32_to_i32(f0);
        HVX_Vector w1 = hvx_round_f32_to_i32(f1);
        HVX_Vector w2 = hvx_round_f32_to_i32(f2);
        HVX_Vector w3 = hvx_round_f32_to_i32(f3);

        HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(w1, w0);
        HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(w3, w2);
        HVX_Vector qv  = Q6_Vb_vpack_VhVh_sat(h23, h01);
        vq[b] = qv;
        if (out_sum) {
            v_sum = Q6_Vw_vrmpyacc_VwVbVb(v_sum, qv, v_ones);
        }
    }
    if (out_sum) {
        v_sum = Q6_Vw_vadd_VwVw(v_sum, Q6_V_vror_VR(v_sum, 64));
        v_sum = Q6_Vw_vadd_VwVw(v_sum, Q6_V_vror_VR(v_sum, 32));
        v_sum = Q6_Vw_vadd_VwVw(v_sum, Q6_V_vror_VR(v_sum, 16));
        v_sum = Q6_Vw_vadd_VwVw(v_sum, Q6_V_vror_VR(v_sum, 8));
        v_sum = Q6_Vw_vadd_VwVw(v_sum, Q6_V_vror_VR(v_sum, 4));
        *out_sum = Q6_R_vextract_VR(v_sum, 0);
    }
    return act_s;
}

static inline float hvx_quant_act_i8(const float * restrict x, int8_t * restrict q_out, uint32_t K, float precomputed_max) {
    return hvx_quant_act_i8_sum(x, q_out, K, precomputed_max, NULL);
}

/*
 * Constant 128-byte unsigned pattern vector for 1-instruction Q6_Vw_vrmpy_VubRb VTCM LUT build!
 * For idx = c0 | (c1 << 2) in 0..15, word[idx] = p0*a0 + n0*(-a0) + p1*a1 + n1*(-a1),
 * whose low 16 bits (halfword 2*idx) are the exact int16_t vlut16 entry for (c0, c1)!
 * Code mapping: 0 -> 0, 1 -> +1, 2 -> -1, 3 -> +2.
 */
static const uint8_t k_lut_vrmpy_pat[128] __attribute__((aligned(128))) = {
    /* c1 = 0 (0) */
    0, 0, 0, 0,   1, 0, 0, 0,   0, 1, 0, 0,   2, 0, 0, 0,
    /* c1 = 1 (+1) */
    0, 0, 1, 0,   1, 0, 1, 0,   0, 1, 1, 0,   2, 0, 1, 0,
    /* c1 = 2 (-1) */
    0, 0, 0, 1,   1, 0, 0, 1,   0, 1, 0, 1,   2, 0, 0, 1,
    /* c1 = 3 (+2) */
    0, 0, 2, 0,   1, 0, 2, 0,   0, 1, 2, 0,   2, 0, 2, 0,
    /* words 16..31 unused by vlut16(..., 0) */
    0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,
    0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,
    0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,
    0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,   0, 0, 0, 0,
};

typedef struct quant_lut_job {
    const float *x_f32;
    int16_t     *vtcm_luts;
    uint32_t     K;       /* Multiple of 128 */
    float        inv_s;   /* 127.0f / gamma */
} quant_lut_job_t;

static inline int32_t pack_lut_pair_quad(int32_t a0, int32_t a1) {
    uint32_t u0 = (uint32_t)(uint8_t)a0;
    uint32_t n0 = (uint32_t)(uint8_t)(-a0);
    uint32_t u1 = (uint32_t)(uint8_t)a1;
    uint32_t n1 = (uint32_t)(uint8_t)(-a1);
    return (int32_t)(u0 | (n0 << 8) | (u1 << 16) | (n1 << 24));
}

typedef struct inline_barrier {
    atomic_uint arrived;
    atomic_uint released;
} inline_barrier_t;

static inline void inline_barrier_init(inline_barrier_t *b) {
    atomic_init(&b->arrived, 0u);
    atomic_init(&b->released, 0u);
}

static inline void inline_barrier_wait(inline_barrier_t *b, uint32_t n_threads) {
    if (n_threads <= 1u) return;
    if (atomic_fetch_add_explicit(&b->arrived, 1u, memory_order_acq_rel) + 1u == n_threads) {
        atomic_store_explicit(&b->released, 1u, memory_order_release);
    } else {
        while (!atomic_load_explicit(&b->released, memory_order_acquire)) {
            hex_pause();
        }
    }
}

typedef struct phase_barrier {
    atomic_uint arrived;
    atomic_uint gen;
} phase_barrier_t;

static inline void phase_barrier_init(phase_barrier_t *b) {
    atomic_init(&b->arrived, 0u);
    atomic_init(&b->gen, 0u);
}

static inline void phase_barrier_wait(phase_barrier_t *b, uint32_t n_threads) {
    if (n_threads <= 1u) return;
    uint32_t my_gen = atomic_load_explicit(&b->gen, memory_order_relaxed);
    if (atomic_fetch_add_explicit(&b->arrived, 1u, memory_order_acq_rel) + 1u == n_threads) {
        atomic_store_explicit(&b->arrived, 0u, memory_order_relaxed);
        atomic_store_explicit(&b->gen, my_gen + 1u, memory_order_release);
    } else {
        while (atomic_load_explicit(&b->gen, memory_order_acquire) == my_gen) {
            hex_pause();
        }
    }
}

/* Core per-thread slice of fused quant + 1-op vrmpy VTCM LUT build */
static inline void hvx_quant_build_luts_slice(
    uint32_t     tid,
    uint32_t     n_threads,
    const float *x_f32,
    int16_t     *vtcm_luts,
    uint32_t     K,
    float        inv_s)
{
    const uint32_t n128 = K / 128u;
    const uint32_t base = n128 / n_threads;
    const uint32_t rem  = n128 % n_threads;
    const uint32_t b0   = tid * base + (tid < rem ? tid : rem);
    const uint32_t b1   = b0 + base + (tid < rem ? 1u : 0u);
    if (b0 >= b1) return;

    const HVX_Vector v_invs = vsplat_f32(inv_s);
    const HVX_Vector v_lo   = vsplat_f32(-127.0f);
    const HVX_Vector v_hi   = vsplat_f32(127.0f);
    const HVX_Vector v_pat  = *(const HVX_Vector *)k_lut_vrmpy_pat;
    const HVX_Vector *vx    = (const HVX_Vector *)x_f32;
    HVX_Vector *dst         = (HVX_Vector *)vtcm_luts;

    int8_t qbuf[128] __attribute__((aligned(128)));

    for (uint32_t b = b0; b < b1; b++) {
        HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[4 * b + 0], v_invs));
        HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[4 * b + 1], v_invs));
        HVX_Vector f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[4 * b + 2], v_invs));
        HVX_Vector f3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vx[4 * b + 3], v_invs));

        f0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f0));
        f1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f1));
        f2 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f2));
        f3 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f3));

        HVX_Vector w0 = hvx_round_f32_to_i32(f0);
        HVX_Vector w1 = hvx_round_f32_to_i32(f1);
        HVX_Vector w2 = hvx_round_f32_to_i32(f2);
        HVX_Vector w3 = hvx_round_f32_to_i32(f3);

        HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(w1, w0);
        HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(w3, w2);
        *(HVX_Vector *)qbuf = Q6_Vb_vpack_VhVh_sat(h23, h01);

        HVX_Vector *d = dst + (size_t)b * 64u;
        for (uint32_t k = 0; k < 64u; k += 4u) {
            int32_t rq0 = pack_lut_pair_quad(qbuf[2 * (k + 0) + 0], qbuf[2 * (k + 0) + 1]);
            int32_t rq1 = pack_lut_pair_quad(qbuf[2 * (k + 1) + 0], qbuf[2 * (k + 1) + 1]);
            int32_t rq2 = pack_lut_pair_quad(qbuf[2 * (k + 2) + 0], qbuf[2 * (k + 2) + 1]);
            int32_t rq3 = pack_lut_pair_quad(qbuf[2 * (k + 3) + 0], qbuf[2 * (k + 3) + 1]);

            d[k + 0] = Q6_Vw_vrmpy_VubRb(v_pat, rq0);
            d[k + 1] = Q6_Vw_vrmpy_VubRb(v_pat, rq1);
            d[k + 2] = Q6_Vw_vrmpy_VubRb(v_pat, rq2);
            d[k + 3] = Q6_Vw_vrmpy_VubRb(v_pat, rq3);
        }
    }
}

/* Fused 4-thread HVX AbsMax-INT8 quantize + 1-op vrmpy VTCM LUT build (zero act_i8 DDR/VTCM roundtrip!) */
static void hvx_quant_build_luts_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    const quant_lut_job_t *j = (const quant_lut_job_t *)arg;
    hvx_quant_build_luts_slice(tid, n_threads, j->x_f32, j->vtcm_luts, j->K, j->inv_s);
}

static inline float hvx_quant_and_build_luts(
    llm_pool_t  *pool,
    const float *x_f32,
    int16_t     *vtcm_luts,
    uint32_t     K,
    float        precomputed_max,
    uint32_t     n_threads)
{
    float max_abs = (precomputed_max >= 0.0f) ? precomputed_max : hvx_absmax_f32(x_f32, K);
    float gamma   = (max_abs > 1e-5f) ? max_abs : 1e-5f;
    quant_lut_job_t qj = { x_f32, vtcm_luts, K, 127.0f / gamma };
    llm_pool_run(pool, hvx_quant_build_luts_worker, &qj, n_threads);
    return gamma / 127.0f;
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 3: 4-Thread 2-Block-Unrolled vlut16 2-Bit GEMV
 *   Fused HVX deinterleave + FP32 dequant + per-row scale + optional bias + optional residual
 * ============================================================================ */

static inline void hvx_epilogue_128_f32(
    HVX_Vector acc_ee,
    HVX_Vector acc_eo,
    HVX_Vector acc_oe,
    HVX_Vector acc_oo,
    HVX_Vector v_act_scale,
    const float * restrict row_scales,
    const float * restrict bias,
    float       * restrict dst,
    int add_residual)
{
    /* Deinterleave 4 int32 vectors into linear rows 0..31, 32..63, 64..95, 96..127 */
    HVX_VectorPair lo64 = Q6_W_vshuff_VVR(acc_oe, acc_ee, -4);
    HVX_VectorPair hi64 = Q6_W_vshuff_VVR(acc_oo, acc_eo, -4);

    HVX_Vector r0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(lo64));
    HVX_Vector r1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(lo64));
    HVX_Vector r2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(hi64));
    HVX_Vector r3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(hi64));

    const HVX_Vector *vs = (const HVX_Vector *)row_scales;
    HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[0], v_act_scale));
    HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[1], v_act_scale));
    HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[2], v_act_scale));
    HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[3], v_act_scale));

    HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(r0, s0);
    HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(r1, s1);
    HVX_Vector q2 = Q6_Vqf32_vmpy_VsfVsf(r2, s2);
    HVX_Vector q3 = Q6_Vqf32_vmpy_VsfVsf(r3, s3);

    if (bias) {
        const HVX_Vector *vb = (const HVX_Vector *)bias;
        q0 = Q6_Vqf32_vadd_Vqf32Vsf(q0, vb[0]);
        q1 = Q6_Vqf32_vadd_Vqf32Vsf(q1, vb[1]);
        q2 = Q6_Vqf32_vadd_Vqf32Vsf(q2, vb[2]);
        q3 = Q6_Vqf32_vadd_Vqf32Vsf(q3, vb[3]);
    }

    HVX_Vector *vd = (HVX_Vector *)dst;
    if (add_residual) {
        q0 = Q6_Vqf32_vadd_Vqf32Vsf(q0, vd[0]);
        q1 = Q6_Vqf32_vadd_Vqf32Vsf(q1, vd[1]);
        q2 = Q6_Vqf32_vadd_Vqf32Vsf(q2, vd[2]);
        q3 = Q6_Vqf32_vadd_Vqf32Vsf(q3, vd[3]);
    }

    vd[0] = Q6_Vsf_equals_Vqf32(q0);
    vd[1] = Q6_Vsf_equals_Vqf32(q1);
    vd[2] = Q6_Vsf_equals_Vqf32(q2);
    vd[3] = Q6_Vsf_equals_Vqf32(q3);
}

typedef struct gemv_2b_job {
    hexrt_llm_ctx_t *ctx;
    const uint8_t   *W;
    const float     *row_scales;
    const float     *bias;
    const int16_t   *vtcm_luts;
    float           *y_out;
    uint32_t         N;
    uint32_t         K;
    float            act_scale;
    int              add_residual;
} gemv_2b_job_t;

/* Fused Quant + VTCM LUT + Multi-Projection 2-bit GEMV job:
 * Kicks off Block-0 Hardware User-DMA BEFORE building VTCM LUTs, hiding LUT build
 * latency behind the cold-start DDR->VTCM DMA transfer in 1 single pool dispatch! */
typedef struct fused_lut_gemv_job {
    hexrt_llm_ctx_t *ctx;
    const float     *x_f32;
    int16_t         *vtcm_luts;
    uint32_t         n_projs;
    const uint8_t   *W[3];
    const float     *row_scales[3];
    const float     *bias[3];
    float           *y_out[3];
    uint32_t         n_blocks[3];
    uint32_t         K;
    float            inv_s;
    float            act_scale;
    int              add_residual;
    inline_barrier_t bar;
    uint64_t         lut_us;
} fused_lut_gemv_job_t;

static inline void hvx_lut_gemv_compute_pair(
    const HVX_Vector * restrict wa,
    const HVX_Vector * restrict wb,
    const HVX_Vector * restrict luts,
    uint32_t K4,
    HVX_Vector v_acts,
    const float * restrict sc_a,
    const float * restrict sc_b,
    const float * restrict bias_a,
    const float * restrict bias_b,
    float       * restrict dst_a,
    float       * restrict dst_b,
    int add_residual)
{
    const HVX_Vector mask_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vzero   = Q6_V_vzero();
    HVX_Vector a_ee = vzero, a_eo = vzero, a_oe = vzero, a_oo = vzero;
    HVX_Vector b_ee = vzero, b_eo = vzero, b_oe = vzero, b_oo = vzero;

    for (uint32_t kg = 0; kg < K4; ) {
        uint32_t chunk = K4 - kg;
        if (chunk > 32u) chunk = 32u;

        HVX_Vector sa_e = vzero, sa_o = vzero;
        HVX_Vector sb_e = vzero, sb_o = vzero;

        for (uint32_t c = 0; c < chunk; c++, kg++) {
            HVX_Vector lut0 = luts[2 * kg + 0];
            HVX_Vector lut1 = luts[2 * kg + 1];
            HVX_Vector vwa  = wa[kg];
            HVX_Vector vwb  = wb[kg];

            HVX_VectorPair pa0 = Q6_Wh_vlut16_VbVhI(Q6_V_vand_VV(vwa, mask_lo), lut0, 0);
            HVX_VectorPair pa1 = Q6_Wh_vlut16_VbVhI(Q6_Vub_vlsr_VubR(vwa, 4),   lut1, 0);
            HVX_VectorPair pb0 = Q6_Wh_vlut16_VbVhI(Q6_V_vand_VV(vwb, mask_lo), lut0, 0);
            HVX_VectorPair pb1 = Q6_Wh_vlut16_VbVhI(Q6_Vub_vlsr_VubR(vwb, 4),   lut1, 0);

            sa_e = Q6_Vh_vadd_VhVh(sa_e, Q6_Vh_vadd_VhVh(Q6_V_lo_W(pa0), Q6_V_lo_W(pa1)));
            sa_o = Q6_Vh_vadd_VhVh(sa_o, Q6_Vh_vadd_VhVh(Q6_V_hi_W(pa0), Q6_V_hi_W(pa1)));
            sb_e = Q6_Vh_vadd_VhVh(sb_e, Q6_Vh_vadd_VhVh(Q6_V_lo_W(pb0), Q6_V_lo_W(pb1)));
            sb_o = Q6_Vh_vadd_VhVh(sb_o, Q6_Vh_vadd_VhVh(Q6_V_hi_W(pb0), Q6_V_hi_W(pb1)));
        }

        HVX_VectorPair wae = Q6_Ww_vunpack_Vh(sa_e);
        HVX_VectorPair wao = Q6_Ww_vunpack_Vh(sa_o);
        a_ee = Q6_Vw_vadd_VwVw(a_ee, Q6_V_lo_W(wae));
        a_eo = Q6_Vw_vadd_VwVw(a_eo, Q6_V_hi_W(wae));
        a_oe = Q6_Vw_vadd_VwVw(a_oe, Q6_V_lo_W(wao));
        a_oo = Q6_Vw_vadd_VwVw(a_oo, Q6_V_hi_W(wao));

        HVX_VectorPair wbe = Q6_Ww_vunpack_Vh(sb_e);
        HVX_VectorPair wbo = Q6_Ww_vunpack_Vh(sb_o);
        b_ee = Q6_Vw_vadd_VwVw(b_ee, Q6_V_lo_W(wbe));
        b_eo = Q6_Vw_vadd_VwVw(b_eo, Q6_V_hi_W(wbe));
        b_oe = Q6_Vw_vadd_VwVw(b_oe, Q6_V_lo_W(wbo));
        b_oo = Q6_Vw_vadd_VwVw(b_oo, Q6_V_hi_W(wbo));
    }

    hvx_epilogue_128_f32(a_ee, a_eo, a_oe, a_oo, v_acts, sc_a, bias_a, dst_a, add_residual);
    hvx_epilogue_128_f32(b_ee, b_eo, b_oe, b_oo, v_acts, sc_b, bias_b, dst_b, add_residual);
}

static inline void hvx_lut_gemv_compute_single(
    const HVX_Vector * restrict wa,
    const HVX_Vector * restrict luts,
    uint32_t K4,
    HVX_Vector v_acts,
    const float * restrict sc_a,
    const float * restrict bias_a,
    float       * restrict dst_a,
    int add_residual)
{
    const HVX_Vector mask_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vzero   = Q6_V_vzero();
    HVX_Vector a_ee = vzero, a_eo = vzero, a_oe = vzero, a_oo = vzero;

    for (uint32_t kg = 0; kg < K4; ) {
        uint32_t chunk = K4 - kg;
        if (chunk > 32u) chunk = 32u;
        HVX_Vector sa_e = vzero, sa_o = vzero;
        for (uint32_t c = 0; c < chunk; c++, kg++) {
            HVX_Vector lut0 = luts[2 * kg + 0];
            HVX_Vector lut1 = luts[2 * kg + 1];
            HVX_Vector vwa  = wa[kg];
            HVX_VectorPair pa0 = Q6_Wh_vlut16_VbVhI(Q6_V_vand_VV(vwa, mask_lo), lut0, 0);
            HVX_VectorPair pa1 = Q6_Wh_vlut16_VbVhI(Q6_Vub_vlsr_VubR(vwa, 4),   lut1, 0);
            sa_e = Q6_Vh_vadd_VhVh(sa_e, Q6_Vh_vadd_VhVh(Q6_V_lo_W(pa0), Q6_V_lo_W(pa1)));
            sa_o = Q6_Vh_vadd_VhVh(sa_o, Q6_Vh_vadd_VhVh(Q6_V_hi_W(pa0), Q6_V_hi_W(pa1)));
        }
        HVX_VectorPair wae = Q6_Ww_vunpack_Vh(sa_e);
        HVX_VectorPair wao = Q6_Ww_vunpack_Vh(sa_o);
        a_ee = Q6_Vw_vadd_VwVw(a_ee, Q6_V_lo_W(wae));
        a_eo = Q6_Vw_vadd_VwVw(a_eo, Q6_V_hi_W(wae));
        a_oe = Q6_Vw_vadd_VwVw(a_oe, Q6_V_lo_W(wao));
        a_oo = Q6_Vw_vadd_VwVw(a_oo, Q6_V_hi_W(wao));
    }

    hvx_epilogue_128_f32(a_ee, a_eo, a_oe, a_oo, v_acts, sc_a, bias_a, dst_a, add_residual);
}

static void hvx_lut_gemv_2bit_range(
    hexrt_llm_ctx_t *ctx,
    uint32_t         tid,
    const uint8_t   *W,
    const float     *row_scales,
    const float     *bias,
    const int16_t   *vtcm_luts,
    float           *y_out,
    uint32_t         K,
    float            act_scale,
    int              add_residual,
    uint32_t         nb_start,
    uint32_t         nb_end)
{
    if (nb_start >= nb_end) return;
    const uint32_t K4        = K / 4u;
    const size_t   blk_bytes = (size_t)K4 * VLEN;
    const HVX_Vector v_acts  = vsplat_f32(act_scale);
    const HVX_Vector *luts   = (const HVX_Vector *)vtcm_luts;

    /* Fast path A: Double-Buffered Hardware User-DMA into VTCM SRAM (2 blocks per DMA tile!)
     * When block count is odd (e.g. 5 blocks/thread for wo/wdown), prime 1 block first (1+2+2)
     * to cut initial cold-start DMA stall in HALF while keeping full 2-block steady state! */
    if (ctx && ctx->dma_slot_bytes >= 2u * blk_bytes && tid < MAX_WORKERS) {
        uint8_t *buf[2] = { ctx->dma_buf[tid][0], ctx->dma_buf[tid][1] };
        hex_dma_desc_1d_t *desc[2] = { ctx->dma_desc[tid][0], ctx->dma_desc[tid][1] };

        uint32_t nb = nb_start;
        uint32_t rem = nb_end - nb_start;
        uint32_t cur_cnt = ((rem & 1u) || rem == 1u) ? 1u : 2u;
        hex_dmstart(desc[0], buf[0], W + (size_t)nb * blk_bytes, (uint32_t)(cur_cnt * blk_bytes));
        hex_dmwait();

        uint32_t slot = 0;
        while (nb < nb_end) {
            uint32_t next_nb  = nb + cur_cnt;
            uint32_t next_cnt = 0;
            if (next_nb < nb_end) {
                next_cnt = (next_nb + 1 < nb_end) ? 2u : 1u;
                hex_dmstart(desc[slot ^ 1], buf[slot ^ 1], W + (size_t)next_nb * blk_bytes,
                            (uint32_t)(next_cnt * blk_bytes));
            }

            if (cur_cnt == 2u) {
                const HVX_Vector *wa = (const HVX_Vector *)buf[slot];
                const HVX_Vector *wb = (const HVX_Vector *)(buf[slot] + blk_bytes);
                hvx_lut_gemv_compute_pair(wa, wb, luts, K4, v_acts,
                    row_scales + (size_t)(nb + 0) * VLEN, row_scales + (size_t)(nb + 1) * VLEN,
                    bias ? (bias + (size_t)(nb + 0) * VLEN) : NULL,
                    bias ? (bias + (size_t)(nb + 1) * VLEN) : NULL,
                    y_out + (size_t)(nb + 0) * VLEN, y_out + (size_t)(nb + 1) * VLEN, add_residual);
            } else {
                const HVX_Vector *wa = (const HVX_Vector *)buf[slot];
                hvx_lut_gemv_compute_single(wa, luts, K4, v_acts,
                    row_scales + (size_t)nb * VLEN, bias ? (bias + (size_t)nb * VLEN) : NULL,
                    y_out + (size_t)nb * VLEN, add_residual);
            }

            if (next_cnt > 0) {
                hex_dmwait();
            }
            nb      = next_nb;
            cur_cnt = next_cnt;
            slot   ^= 1u;
        }
        return;
    }

    /* Fast path B: Single-block Hardware User-DMA into VTCM SRAM */
    if (ctx && ctx->dma_slot_bytes >= blk_bytes && tid < MAX_WORKERS) {
        uint8_t *buf[2] = { ctx->dma_buf[tid][0], ctx->dma_buf[tid][1] };
        hex_dma_desc_1d_t *desc[2] = { ctx->dma_desc[tid][0], ctx->dma_desc[tid][1] };

        hex_dmstart(desc[0], buf[0], W + (size_t)nb_start * blk_bytes, (uint32_t)blk_bytes);
        hex_dmwait();

        uint32_t slot = 0;
        for (uint32_t nb = nb_start; nb < nb_end; nb++) {
            if (nb + 1 < nb_end) {
                hex_dmstart(desc[slot ^ 1], buf[slot ^ 1], W + (size_t)(nb + 1) * blk_bytes, (uint32_t)blk_bytes);
            }
            hvx_lut_gemv_compute_single((const HVX_Vector *)buf[slot], luts, K4, v_acts,
                row_scales + (size_t)nb * VLEN, bias ? (bias + (size_t)nb * VLEN) : NULL,
                y_out + (size_t)nb * VLEN, add_residual);
            if (nb + 1 < nb_end) hex_dmwait();
            slot ^= 1u;
        }
        return;
    }

    /* Fallback path: Direct L2-prefetched DRAM streaming */
    const size_t max_pf = 163840u;
    uint32_t nb = nb_start;
    if (nb < nb_end) {
        size_t pf_n = (nb + 1 < nb_end) ? (2 * blk_bytes) : blk_bytes;
        if (pf_n > max_pf) pf_n = max_pf;
        hex_l2fetch_bytes(W + (size_t)nb * blk_bytes, pf_n);
    }
    for (; nb + 1 < nb_end; nb += 2) {
        if (nb + 2 < nb_end) {
            size_t pf_n = (nb + 3 < nb_end) ? (2 * blk_bytes) : blk_bytes;
            if (pf_n > max_pf) pf_n = max_pf;
            hex_l2fetch_bytes(W + (size_t)(nb + 2) * blk_bytes, pf_n);
        }
        const HVX_Vector *wa = (const HVX_Vector *)(W + (size_t)(nb + 0) * blk_bytes);
        const HVX_Vector *wb = (const HVX_Vector *)(W + (size_t)(nb + 1) * blk_bytes);
        hvx_lut_gemv_compute_pair(wa, wb, luts, K4, v_acts,
            row_scales + (size_t)(nb + 0) * VLEN, row_scales + (size_t)(nb + 1) * VLEN,
            bias ? (bias + (size_t)(nb + 0) * VLEN) : NULL,
            bias ? (bias + (size_t)(nb + 1) * VLEN) : NULL,
            y_out + (size_t)(nb + 0) * VLEN, y_out + (size_t)(nb + 1) * VLEN, add_residual);
    }
    if (nb < nb_end) {
        const HVX_Vector *wa = (const HVX_Vector *)(W + (size_t)nb * blk_bytes);
        hvx_lut_gemv_compute_single(wa, luts, K4, v_acts,
            row_scales + (size_t)nb * VLEN, bias ? (bias + (size_t)nb * VLEN) : NULL,
            y_out + (size_t)nb * VLEN, add_residual);
    }
}

static void hvx_lut_gemv_2bit_f32_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    const gemv_2b_job_t *j = (const gemv_2b_job_t *)arg;
    const uint32_t n_blocks = j->N / VLEN;
    const uint32_t bpt      = (n_blocks + n_threads - 1u) / n_threads;
    const uint32_t nb_start = tid * bpt;
    uint32_t nb_end         = nb_start + bpt;
    if (nb_start >= n_blocks) return;
    if (nb_end > n_blocks) nb_end = n_blocks;
    hvx_lut_gemv_2bit_range(j->ctx, tid, j->W, j->row_scales, j->bias, j->vtcm_luts,
                            j->y_out, j->K, j->act_scale, j->add_residual, nb_start, nb_end);
}

/* Fused Quant+LUT + Multi-Projection 2-bit GEMV worker:
 * 1. Starts initial DDR->VTCM User-DMA into slot 0 IMMEDIATELY before building LUTs!
 * 2. All 4 threads build VTCM LUTs in parallel while Block 0 DMAs from DDR in the background!
 * 3. Lightweight inline spin barrier -> dmwait (already done!) -> seamless multi-proj 2-block DMA GEMV! */
static void hvx_fused_lut_gemv_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    fused_lut_gemv_job_t *j = (fused_lut_gemv_job_t *)arg;
    uint32_t total_blocks = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) total_blocks += j->n_blocks[p];

    const uint32_t base = total_blocks / n_threads;
    const uint32_t rem  = total_blocks % n_threads;
    uint32_t g_start    = tid * base + (tid < rem ? tid : rem);
    uint32_t g_end      = g_start + base + (tid < rem ? 1u : 0u);

    typedef struct seg {
        uint32_t p;
        uint32_t nb;
        uint32_t nb_end;
    } seg_t;
    seg_t segs[3];
    uint32_t n_segs = 0;
    uint32_t p_off = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) {
        uint32_t p_end = p_off + j->n_blocks[p];
        uint32_t s = (g_start > p_off) ? g_start : p_off;
        uint32_t e = (g_end   < p_end) ? g_end   : p_end;
        if (s < e) {
            segs[n_segs].p      = p;
            segs[n_segs].nb     = s - p_off;
            segs[n_segs].nb_end = e - p_off;
            n_segs++;
        }
        p_off = p_end;
    }

    const uint32_t K4        = j->K / 4u;
    const size_t   blk_bytes = (size_t)K4 * VLEN;
    hexrt_llm_ctx_t *ctx     = j->ctx;
    const int use_dma2 = (n_segs > 0 && ctx && ctx->dma_slot_bytes >= 2u * blk_bytes && tid < MAX_WORKERS);

    uint32_t init_cnt = 0;
    if (use_dma2) {
        uint32_t cur_p = segs[0].p;
        uint32_t cur_nb = segs[0].nb;
        uint32_t cur_rem = segs[0].nb_end - cur_nb;
        /* Since LUT build (~3-5 us) runs in parallel with this DMA, prime 2 blocks when available! */
        init_cnt = ((cur_rem & 1u) || cur_rem == 1u) ? 1u : 2u;
        hex_dmstart(ctx->dma_desc[tid][0], ctx->dma_buf[tid][0],
                    j->W[cur_p] + (size_t)cur_nb * blk_bytes,
                    (uint32_t)(init_cnt * blk_bytes));
    }

    uint64_t tl0 = (tid == 0) ? qtimer_us() : 0;
    hvx_quant_build_luts_slice(tid, n_threads, j->x_f32, j->vtcm_luts, j->K, j->inv_s);
    inline_barrier_wait(&j->bar, n_threads);
    if (tid == 0) j->lut_us = qtimer_us() - tl0;

    if (n_segs == 0) return;

    if (use_dma2) {
        const HVX_Vector v_acts  = vsplat_f32(j->act_scale);
        const HVX_Vector *luts   = (const HVX_Vector *)j->vtcm_luts;
        uint8_t *buf[2]          = { ctx->dma_buf[tid][0], ctx->dma_buf[tid][1] };
        hex_dma_desc_1d_t *desc[2] = { ctx->dma_desc[tid][0], ctx->dma_desc[tid][1] };
        const int add_res        = j->add_residual;

        uint32_t si      = 0;
        uint32_t nb      = segs[0].nb;
        uint32_t cur_p   = segs[0].p;
        uint32_t cur_cnt = init_cnt;

        hex_dmwait(); /* Initial tile already prefetched during LUT build! */

        uint32_t slot = 0;
        for (;;) {
            uint32_t next_si  = si;
            uint32_t next_nb  = nb + cur_cnt;
            uint32_t next_cnt = 0;
            uint32_t next_p   = cur_p;
            if (next_nb >= segs[next_si].nb_end) {
                next_si++;
                if (next_si < n_segs) {
                    next_nb = segs[next_si].nb;
                }
            }
            if (next_si < n_segs) {
                next_p = segs[next_si].p;
                uint32_t nrem = segs[next_si].nb_end - next_nb;
                next_cnt = (nrem >= 2u) ? 2u : 1u;
                hex_dmstart(desc[slot ^ 1], buf[slot ^ 1],
                            j->W[next_p] + (size_t)next_nb * blk_bytes,
                            (uint32_t)(next_cnt * blk_bytes));
            }

            if (cur_cnt == 2u) {
                const HVX_Vector *wa = (const HVX_Vector *)buf[slot];
                const HVX_Vector *wb = (const HVX_Vector *)(buf[slot] + blk_bytes);
                hvx_lut_gemv_compute_pair(wa, wb, luts, K4, v_acts,
                    j->row_scales[cur_p] + (size_t)(nb + 0) * VLEN,
                    j->row_scales[cur_p] + (size_t)(nb + 1) * VLEN,
                    j->bias[cur_p] ? (j->bias[cur_p] + (size_t)(nb + 0) * VLEN) : NULL,
                    j->bias[cur_p] ? (j->bias[cur_p] + (size_t)(nb + 1) * VLEN) : NULL,
                    j->y_out[cur_p] + (size_t)(nb + 0) * VLEN,
                    j->y_out[cur_p] + (size_t)(nb + 1) * VLEN, add_res);
            } else {
                hvx_lut_gemv_compute_single((const HVX_Vector *)buf[slot], luts, K4, v_acts,
                    j->row_scales[cur_p] + (size_t)nb * VLEN,
                    j->bias[cur_p] ? (j->bias[cur_p] + (size_t)nb * VLEN) : NULL,
                    j->y_out[cur_p] + (size_t)nb * VLEN, add_res);
            }

            if (next_cnt == 0) break;
            hex_dmwait();
            si      = next_si;
            nb      = next_nb;
            cur_p   = next_p;
            cur_cnt = next_cnt;
            slot   ^= 1u;
        }
        return;
    }

    for (uint32_t s = 0; s < n_segs; s++) {
        uint32_t p = segs[s].p;
        hvx_lut_gemv_2bit_range(ctx, tid, j->W[p], j->row_scales[p], j->bias[p], j->vtcm_luts,
                                j->y_out[p], j->K, j->act_scale, j->add_residual, segs[s].nb, segs[s].nb_end);
    }
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 3b: Dual-Issue vrmpy Batched Multi-Token (M=2..32) 2-Bit GEMM
 *   - ZERO VTCM LUTs needed (fits M=32 tokens + double-buffered DMA easily in 6-8 MiB VTCM!)
 *   - Maps 2-bit weight codes {0,1,2,3} -> unsigned w+1 in {1,2,0,3} ONCE per K_tile across all M tokens
 *   - Uses dual-issue Q6_Vw_vrmpyacc_VwVubRb (32 vrmpy in 18 packets, ZERO spills, ZERO vsplat!)
 *   - Exact int32 identity: sum(w*a) = sum((w+1)*a) - sum(a) -> 100% bit-exact with M=1 vlut16!
 * ============================================================================ */

#define MAX_BATCH_M   32u
#define VRMPY_KTILE_KG 128u /* 128 kg steps = 512 K-elems -> 64 KB unpacked tile/thread in VTCM */

/* vlut32(..., 0) reads byte[2*idx] for idx in 0..15 (duplicated at 2*idx+1 & upper 64B).
 * Maps 2-bit codes {0,1,2,3} -> unsigned w_u8 = kCode2Val[c] + 1 = {1, 2, 0, 3}:
 *   idx = (c1 << 2) | c0: k_w2u_tbl_lo extracts c0, k_w2u_tbl_hi extracts c1. */
static const uint8_t k_w2u_tbl_lo[128] __attribute__((aligned(128))) = {
    1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,
    1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,
    1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,
    1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,  1,1, 2,2, 0,0, 3,3,
};

static const uint8_t k_w2u_tbl_hi[128] __attribute__((aligned(128))) = {
    1,1, 1,1, 1,1, 1,1,  2,2, 2,2, 2,2, 2,2,  0,0, 0,0, 0,0, 0,0,  3,3, 3,3, 3,3, 3,3,
    1,1, 1,1, 1,1, 1,1,  2,2, 2,2, 2,2, 2,2,  0,0, 0,0, 0,0, 0,0,  3,3, 3,3, 3,3, 3,3,
    1,1, 1,1, 1,1, 1,1,  2,2, 2,2, 2,2, 2,2,  0,0, 0,0, 0,0, 0,0,  3,3, 3,3, 3,3, 3,3,
    1,1, 1,1, 1,1, 1,1,  2,2, 2,2, 2,2, 2,2,  0,0, 0,0, 0,0, 0,0,  3,3, 3,3, 3,3, 3,3,
};

/* Unpack n kg-steps of packed 2-bit weights [n][128 rows] -> 4 linear vrmpy-ready uint8 tiles:
 * w0 = rows 0..31, w1 = rows 32..63, w2 = rows 64..95, w3 = rows 96..127 (each word = 4 K-elems). */
__attribute__((noinline))
static void hvx_unpack_2bit_tile_u8(
    const HVX_Vector * restrict wa,
    HVX_Vector * restrict w0,
    HVX_Vector * restrict w1,
    HVX_Vector * restrict w2,
    HVX_Vector * restrict w3,
    uint32_t n)
{
    const HVX_Vector mask = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector tlo  = *(const HVX_Vector *)k_w2u_tbl_lo;
    const HVX_Vector thi  = *(const HVX_Vector *)k_w2u_tbl_hi;

    for (uint32_t k = 0; k < n; k++) {
        HVX_Vector v  = wa[k];
        HVX_Vector lo = Q6_V_vand_VV(v, mask);
        HVX_Vector hi = Q6_Vub_vlsr_VubR(v, 4);

        HVX_Vector d0 = Q6_Vb_vlut32_VbVbI(lo, tlo, 0);
        HVX_Vector d1 = Q6_Vb_vlut32_VbVbI(lo, thi, 0);
        HVX_Vector d2 = Q6_Vb_vlut32_VbVbI(hi, tlo, 0);
        HVX_Vector d3 = Q6_Vb_vlut32_VbVbI(hi, thi, 0);

        HVX_VectorPair p01 = Q6_W_vshuff_VVR(d1, d0, -1);
        HVX_VectorPair p23 = Q6_W_vshuff_VVR(d3, d2, -1);
        HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -2);
        HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -2);

        w0[k] = Q6_V_lo_W(q01);
        w1[k] = Q6_V_hi_W(q01);
        w2[k] = Q6_V_lo_W(q23);
        w3[k] = Q6_V_hi_W(q23);
    }
}

/* Dual-issue 4-row-group (128 rows) x 4-token VubRb micro-kernel:
 * 32 vrmpy instructions per 18 VLIW packets, 0 stack spills, 0 vsplat! */
__attribute__((noinline))
static void hvx_vrmpy_gemm_4x4_u8(
    const HVX_Vector * restrict w0,
    const HVX_Vector * restrict w1,
    const HVX_Vector * restrict w2,
    const HVX_Vector * restrict w3,
    const int32_t    * restrict a0,
    const int32_t    * restrict a1,
    const int32_t    * restrict a2,
    const int32_t    * restrict a3,
    HVX_Vector       * restrict acc,
    uint32_t n_pairs)
{
    HVX_Vector c00 = acc[0],  c01 = acc[1],  c02 = acc[2],  c03 = acc[3];
    HVX_Vector c10 = acc[4],  c11 = acc[5],  c12 = acc[6],  c13 = acc[7];
    HVX_Vector c20 = acc[8],  c21 = acc[9],  c22 = acc[10], c23 = acc[11];
    HVX_Vector c30 = acc[12], c31 = acc[13], c32 = acc[14], c33 = acc[15];

    for (uint32_t p = 0; p < n_pairs; p++) {
        uint32_t k0 = 2u * p, k1 = k0 + 1u;
        int32_t r0 = a0[k0], r1 = a1[k0], r2 = a2[k0], r3 = a3[k0];
        HVX_Vector vw0 = w0[k0], vw1 = w1[k0], vw2 = w2[k0], vw3 = w3[k0];
        c00 = Q6_Vw_vrmpyacc_VwVubRb(c00, vw0, r0); c01 = Q6_Vw_vrmpyacc_VwVubRb(c01, vw1, r0);
        c02 = Q6_Vw_vrmpyacc_VwVubRb(c02, vw2, r0); c03 = Q6_Vw_vrmpyacc_VwVubRb(c03, vw3, r0);
        c10 = Q6_Vw_vrmpyacc_VwVubRb(c10, vw0, r1); c11 = Q6_Vw_vrmpyacc_VwVubRb(c11, vw1, r1);
        c12 = Q6_Vw_vrmpyacc_VwVubRb(c12, vw2, r1); c13 = Q6_Vw_vrmpyacc_VwVubRb(c13, vw3, r1);
        c20 = Q6_Vw_vrmpyacc_VwVubRb(c20, vw0, r2); c21 = Q6_Vw_vrmpyacc_VwVubRb(c21, vw1, r2);
        c22 = Q6_Vw_vrmpyacc_VwVubRb(c22, vw2, r2); c23 = Q6_Vw_vrmpyacc_VwVubRb(c23, vw3, r2);
        c30 = Q6_Vw_vrmpyacc_VwVubRb(c30, vw0, r3); c31 = Q6_Vw_vrmpyacc_VwVubRb(c31, vw1, r3);
        c32 = Q6_Vw_vrmpyacc_VwVubRb(c32, vw2, r3); c33 = Q6_Vw_vrmpyacc_VwVubRb(c33, vw3, r3);

        r0 = a0[k1]; r1 = a1[k1]; r2 = a2[k1]; r3 = a3[k1];
        vw0 = w0[k1]; vw1 = w1[k1]; vw2 = w2[k1]; vw3 = w3[k1];
        c00 = Q6_Vw_vrmpyacc_VwVubRb(c00, vw0, r0); c01 = Q6_Vw_vrmpyacc_VwVubRb(c01, vw1, r0);
        c02 = Q6_Vw_vrmpyacc_VwVubRb(c02, vw2, r0); c03 = Q6_Vw_vrmpyacc_VwVubRb(c03, vw3, r0);
        c10 = Q6_Vw_vrmpyacc_VwVubRb(c10, vw0, r1); c11 = Q6_Vw_vrmpyacc_VwVubRb(c11, vw1, r1);
        c12 = Q6_Vw_vrmpyacc_VwVubRb(c12, vw2, r1); c13 = Q6_Vw_vrmpyacc_VwVubRb(c13, vw3, r1);
        c20 = Q6_Vw_vrmpyacc_VwVubRb(c20, vw0, r2); c21 = Q6_Vw_vrmpyacc_VwVubRb(c21, vw1, r2);
        c22 = Q6_Vw_vrmpyacc_VwVubRb(c22, vw2, r2); c23 = Q6_Vw_vrmpyacc_VwVubRb(c23, vw3, r2);
        c30 = Q6_Vw_vrmpyacc_VwVubRb(c30, vw0, r3); c31 = Q6_Vw_vrmpyacc_VwVubRb(c31, vw1, r3);
        c32 = Q6_Vw_vrmpyacc_VwVubRb(c32, vw2, r3); c33 = Q6_Vw_vrmpyacc_VwVubRb(c33, vw3, r3);
    }

    acc[0]  = c00; acc[1]  = c01; acc[2]  = c02; acc[3]  = c03;
    acc[4]  = c10; acc[5]  = c11; acc[6]  = c12; acc[7]  = c13;
    acc[8]  = c20; acc[9]  = c21; acc[10] = c22; acc[11] = c23;
    acc[12] = c30; acc[13] = c31; acc[14] = c32; acc[15] = c33;
}

__attribute__((noinline))
static void hvx_vrmpy_gemm_4x2_u8(
    const HVX_Vector * restrict w0,
    const HVX_Vector * restrict w1,
    const HVX_Vector * restrict w2,
    const HVX_Vector * restrict w3,
    const int32_t    * restrict a0,
    const int32_t    * restrict a1,
    HVX_Vector       * restrict acc,
    uint32_t n_pairs)
{
    HVX_Vector c00 = acc[0], c01 = acc[1], c02 = acc[2], c03 = acc[3];
    HVX_Vector c10 = acc[4], c11 = acc[5], c12 = acc[6], c13 = acc[7];

    for (uint32_t p = 0; p < n_pairs; p++) {
        uint32_t k0 = 2u * p, k1 = k0 + 1u;
        int32_t r0 = a0[k0], r1 = a1[k0];
        HVX_Vector vw0 = w0[k0], vw1 = w1[k0], vw2 = w2[k0], vw3 = w3[k0];
        c00 = Q6_Vw_vrmpyacc_VwVubRb(c00, vw0, r0); c01 = Q6_Vw_vrmpyacc_VwVubRb(c01, vw1, r0);
        c02 = Q6_Vw_vrmpyacc_VwVubRb(c02, vw2, r0); c03 = Q6_Vw_vrmpyacc_VwVubRb(c03, vw3, r0);
        c10 = Q6_Vw_vrmpyacc_VwVubRb(c10, vw0, r1); c11 = Q6_Vw_vrmpyacc_VwVubRb(c11, vw1, r1);
        c12 = Q6_Vw_vrmpyacc_VwVubRb(c12, vw2, r1); c13 = Q6_Vw_vrmpyacc_VwVubRb(c13, vw3, r1);

        r0 = a0[k1]; r1 = a1[k1];
        vw0 = w0[k1]; vw1 = w1[k1]; vw2 = w2[k1]; vw3 = w3[k1];
        c00 = Q6_Vw_vrmpyacc_VwVubRb(c00, vw0, r0); c01 = Q6_Vw_vrmpyacc_VwVubRb(c01, vw1, r0);
        c02 = Q6_Vw_vrmpyacc_VwVubRb(c02, vw2, r0); c03 = Q6_Vw_vrmpyacc_VwVubRb(c03, vw3, r0);
        c10 = Q6_Vw_vrmpyacc_VwVubRb(c10, vw0, r1); c11 = Q6_Vw_vrmpyacc_VwVubRb(c11, vw1, r1);
        c12 = Q6_Vw_vrmpyacc_VwVubRb(c12, vw2, r1); c13 = Q6_Vw_vrmpyacc_VwVubRb(c13, vw3, r1);
    }

    acc[0] = c00; acc[1] = c01; acc[2] = c02; acc[3] = c03;
    acc[4] = c10; acc[5] = c11; acc[6] = c12; acc[7] = c13;
}

__attribute__((noinline))
static void hvx_vrmpy_gemm_4x1_u8(
    const HVX_Vector * restrict w0,
    const HVX_Vector * restrict w1,
    const HVX_Vector * restrict w2,
    const HVX_Vector * restrict w3,
    const int32_t    * restrict a0,
    HVX_Vector       * restrict acc,
    uint32_t n_pairs)
{
    HVX_Vector c00 = acc[0], c01 = acc[1], c02 = acc[2], c03 = acc[3];
    for (uint32_t p = 0; p < n_pairs; p++) {
        uint32_t k0 = 2u * p, k1 = k0 + 1u;
        int32_t r0 = a0[k0];
        c00 = Q6_Vw_vrmpyacc_VwVubRb(c00, w0[k0], r0); c01 = Q6_Vw_vrmpyacc_VwVubRb(c01, w1[k0], r0);
        c02 = Q6_Vw_vrmpyacc_VwVubRb(c02, w2[k0], r0); c03 = Q6_Vw_vrmpyacc_VwVubRb(c03, w3[k0], r0);
        r0 = a0[k1];
        c00 = Q6_Vw_vrmpyacc_VwVubRb(c00, w0[k1], r0); c01 = Q6_Vw_vrmpyacc_VwVubRb(c01, w1[k1], r0);
        c02 = Q6_Vw_vrmpyacc_VwVubRb(c02, w2[k1], r0); c03 = Q6_Vw_vrmpyacc_VwVubRb(c03, w3[k1], r0);
    }
    acc[0] = c00; acc[1] = c01; acc[2] = c02; acc[3] = c03;
}

/* Linear-order 128-row FP32 epilogue for vrmpy (subtracts sum_a[m], NO vshuff needed!) */
static inline void hvx_epilogue_linear_128_f32(
    HVX_Vector c0,
    HVX_Vector c1,
    HVX_Vector c2,
    HVX_Vector c3,
    int32_t    sum_a,
    HVX_Vector v_act_scale,
    const float * restrict row_scales,
    const float * restrict bias,
    float       * restrict dst,
    int add_residual)
{
    const HVX_Vector v_sa = Q6_V_vsplat_R(sum_a);
    HVX_Vector r0 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(c0, v_sa));
    HVX_Vector r1 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(c1, v_sa));
    HVX_Vector r2 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(c2, v_sa));
    HVX_Vector r3 = Q6_Vsf_equals_Vw(Q6_Vw_vsub_VwVw(c3, v_sa));

    const HVX_Vector *vs = (const HVX_Vector *)row_scales;
    HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[0], v_act_scale));
    HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[1], v_act_scale));
    HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[2], v_act_scale));
    HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[3], v_act_scale));

    HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(r0, s0);
    HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(r1, s1);
    HVX_Vector q2 = Q6_Vqf32_vmpy_VsfVsf(r2, s2);
    HVX_Vector q3 = Q6_Vqf32_vmpy_VsfVsf(r3, s3);

    if (bias) {
        const HVX_Vector *vb = (const HVX_Vector *)bias;
        q0 = Q6_Vqf32_vadd_Vqf32Vsf(q0, vb[0]);
        q1 = Q6_Vqf32_vadd_Vqf32Vsf(q1, vb[1]);
        q2 = Q6_Vqf32_vadd_Vqf32Vsf(q2, vb[2]);
        q3 = Q6_Vqf32_vadd_Vqf32Vsf(q3, vb[3]);
    }

    HVX_Vector *vd = (HVX_Vector *)dst;
    if (add_residual) {
        q0 = Q6_Vqf32_vadd_Vqf32Vsf(q0, vd[0]);
        q1 = Q6_Vqf32_vadd_Vqf32Vsf(q1, vd[1]);
        q2 = Q6_Vqf32_vadd_Vqf32Vsf(q2, vd[2]);
        q3 = Q6_Vqf32_vadd_Vqf32Vsf(q3, vd[3]);
    }

    vd[0] = Q6_Vsf_equals_Vqf32(q0);
    vd[1] = Q6_Vsf_equals_Vqf32(q1);
    vd[2] = Q6_Vsf_equals_Vqf32(q2);
    vd[3] = Q6_Vsf_equals_Vqf32(q3);
}

static inline void hvx_vrmpy_gemm_block_mN(
    const HVX_Vector * restrict wa,
    HVX_Vector       * restrict w_tile, /* 4 * VRMPY_KTILE_KG vectors in VTCM */
    HVX_Vector       * restrict acc,    /* M * 4 vectors in VTCM */
    const int32_t    * restrict act32_base,
    size_t   act32_stride,
    uint32_t M,
    uint32_t K4,
    const float   * restrict act_scales,
    const int32_t * restrict act_sums,
    const float   * restrict row_scales,
    const float   * restrict bias,
    float         * restrict y_base,
    size_t   y_stride_f32,
    int      add_residual)
{
    const HVX_Vector vzero = Q6_V_vzero();
    for (uint32_t i = 0; i < M * 4u; i++) acc[i] = vzero;

    HVX_Vector *w0 = w_tile + 0u * VRMPY_KTILE_KG;
    HVX_Vector *w1 = w_tile + 1u * VRMPY_KTILE_KG;
    HVX_Vector *w2 = w_tile + 2u * VRMPY_KTILE_KG;
    HVX_Vector *w3 = w_tile + 3u * VRMPY_KTILE_KG;

    for (uint32_t k_off = 0; k_off < K4; k_off += VRMPY_KTILE_KG) {
        uint32_t k_cnt = K4 - k_off;
        if (k_cnt > VRMPY_KTILE_KG) k_cnt = VRMPY_KTILE_KG;
        uint32_t n_pairs = k_cnt >> 1;

        hvx_unpack_2bit_tile_u8(wa + k_off, w0, w1, w2, w3, k_cnt);

        uint32_t m = 0;
        for (; m + 4u <= M; m += 4u) {
            hvx_vrmpy_gemm_4x4_u8(
                w0, w1, w2, w3,
                act32_base + (size_t)(m + 0u) * act32_stride + k_off,
                act32_base + (size_t)(m + 1u) * act32_stride + k_off,
                act32_base + (size_t)(m + 2u) * act32_stride + k_off,
                act32_base + (size_t)(m + 3u) * act32_stride + k_off,
                acc + (size_t)m * 4u, n_pairs);
        }
        if (m + 2u <= M) {
            hvx_vrmpy_gemm_4x2_u8(
                w0, w1, w2, w3,
                act32_base + (size_t)(m + 0u) * act32_stride + k_off,
                act32_base + (size_t)(m + 1u) * act32_stride + k_off,
                acc + (size_t)m * 4u, n_pairs);
            m += 2u;
        }
        if (m < M) {
            hvx_vrmpy_gemm_4x1_u8(
                w0, w1, w2, w3,
                act32_base + (size_t)m * act32_stride + k_off,
                acc + (size_t)m * 4u, n_pairs);
        }
    }

    for (uint32_t m = 0; m < M; m++) {
        HVX_Vector *am = acc + (size_t)m * 4u;
        hvx_epilogue_linear_128_f32(
            am[0], am[1], am[2], am[3],
            act_sums[m], vsplat_f32(act_scales[m]),
            row_scales, bias, y_base + (size_t)m * y_stride_f32, add_residual);
    }
}

typedef struct vrmpy_gemm_batch_job {
    hexrt_llm_ctx_t *ctx;
    uint8_t         *dma_buf[MAX_WORKERS][2];
    HVX_Vector      *w_tile[MAX_WORKERS];
    HVX_Vector      *acc_buf[MAX_WORKERS];
    size_t           dma_slot_bytes;
    const float     *x_in;           /* [M, x_stride_f32] */
    size_t           x_stride_f32;
    const float     *norm_w;         /* optional RMSNorm weight [K] */
    float           *x_norm_out;     /* [M, K] scratch when norm_w != NULL */
    float            rms_norm_eps;
    int8_t          *act_i8;         /* [M, K] in L2-cached heap */
    uint32_t         M;              /* 2..32 */
    uint32_t         n_projs;
    const uint8_t   *W[3];
    const float     *row_scales[3];
    const float     *bias[3];
    float           *y_out[3];       /* [M, y_stride_f32[p]] */
    size_t           y_stride_f32[3];
    uint32_t         n_blocks[3];
    uint32_t         K;
    float            act_scale[MAX_BATCH_M];
    int32_t          act_sum[MAX_BATCH_M];
    int              add_residual;
    inline_barrier_t bar;
    uint64_t         prep_us;
} vrmpy_gemm_batch_job_t;

__attribute__((noinline))
static void hvx_vrmpy_gemm_batch_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    vrmpy_gemm_batch_job_t *j = (vrmpy_gemm_batch_job_t *)arg;
    const uint32_t M = j->M;

    uint32_t total_blocks = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) total_blocks += j->n_blocks[p];

    const uint32_t base = total_blocks / n_threads;
    const uint32_t rem  = total_blocks % n_threads;
    uint32_t g_start    = tid * base + (tid < rem ? tid : rem);
    uint32_t g_end      = g_start + base + (tid < rem ? 1u : 0u);

    typedef struct seg { uint32_t p, nb, nb_end; } seg_t;
    seg_t segs[3];
    uint32_t n_segs = 0, p_off = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) {
        uint32_t p_end = p_off + j->n_blocks[p];
        uint32_t s = (g_start > p_off) ? g_start : p_off;
        uint32_t e = (g_end   < p_end) ? g_end   : p_end;
        if (s < e) {
            segs[n_segs].p      = p;
            segs[n_segs].nb     = s - p_off;
            segs[n_segs].nb_end = e - p_off;
            n_segs++;
        }
        p_off = p_end;
    }

    const uint32_t K         = j->K;
    const uint32_t K4        = K / 4u;
    const size_t   blk_bytes = (size_t)K4 * VLEN;
    hexrt_llm_ctx_t *ctx     = j->ctx;
    const int use_dma = (n_segs > 0 && ctx && j->dma_slot_bytes >= blk_bytes && tid < MAX_WORKERS);

    /* Kick off Block-0 DDR->VTCM User-DMA BEFORE parallel RMSNorm + INT8 Quant! */
    if (use_dma) {
        hex_dmstart(ctx->dma_desc[tid][0], j->dma_buf[tid][0],
                    j->W[segs[0].p] + (size_t)segs[0].nb * blk_bytes, (uint32_t)blk_bytes);
    }

    /* 4-thread parallel (optional RMSNorm) + AbsMax INT8 quantization + sum_a[m] */
    uint64_t tp0 = (tid == 0) ? qtimer_us() : 0;
    for (uint32_t m = tid; m < M; m += n_threads) {
        const float *xm = j->x_in + (size_t)m * j->x_stride_f32;
        float pre_max = -1.0f;
        if (j->norm_w) {
            float *xn = j->x_norm_out + (size_t)m * K;
            pre_max = hvx_rmsnorm_f32(xm, j->norm_w, xn, K, j->rms_norm_eps);
            xm = xn;
        }
        j->act_scale[m] = hvx_quant_act_i8_sum(xm, j->act_i8 + (size_t)m * K, K, pre_max, &j->act_sum[m]);
    }
    inline_barrier_wait(&j->bar, n_threads);
    if (tid == 0) j->prep_us = qtimer_us() - tp0;

    if (n_segs == 0) return;
    const int32_t *act32_base = (const int32_t *)j->act_i8;
    HVX_Vector *w_tile = j->w_tile[tid];
    HVX_Vector *acc    = j->acc_buf[tid];

    if (use_dma) {
        uint8_t *buf[2] = { j->dma_buf[tid][0], j->dma_buf[tid][1] };
        hex_dma_desc_1d_t *desc[2] = { ctx->dma_desc[tid][0], ctx->dma_desc[tid][1] };
        hex_dmwait();

        uint32_t si = 0, nb = segs[0].nb, slot = 0;
        for (;;) {
            uint32_t cur_p = segs[si].p;
            uint32_t next_si = si, next_nb = nb + 1u;
            if (next_nb >= segs[next_si].nb_end) {
                next_si++;
                if (next_si < n_segs) next_nb = segs[next_si].nb;
            }
            if (next_si < n_segs) {
                hex_dmstart(desc[slot ^ 1], buf[slot ^ 1],
                            j->W[segs[next_si].p] + (size_t)next_nb * blk_bytes,
                            (uint32_t)blk_bytes);
            }

            hvx_vrmpy_gemm_block_mN(
                (const HVX_Vector *)buf[slot], w_tile, acc, act32_base, K4, M, K4,
                j->act_scale, j->act_sum,
                j->row_scales[cur_p] + (size_t)nb * VLEN,
                j->bias[cur_p] ? (j->bias[cur_p] + (size_t)nb * VLEN) : NULL,
                j->y_out[cur_p] + (size_t)nb * VLEN, j->y_stride_f32[cur_p],
                j->add_residual);

            if (next_si >= n_segs) break;
            hex_dmwait();
            si = next_si;
            nb = next_nb;
            slot ^= 1u;
        }
        return;
    }

    for (uint32_t si = 0; si < n_segs; si++) {
        uint32_t p = segs[si].p;
        for (uint32_t nb = segs[si].nb; nb < segs[si].nb_end; nb++) {
            const HVX_Vector *wa = (const HVX_Vector *)(j->W[p] + (size_t)nb * blk_bytes);
            if (nb + 1u < segs[si].nb_end) {
                hex_l2fetch_bytes(j->W[p] + (size_t)(nb + 1u) * blk_bytes, blk_bytes > 65536u ? 65536u : blk_bytes);
            }
            hvx_vrmpy_gemm_block_mN(
                wa, w_tile, acc, act32_base, K4, M, K4,
                j->act_scale, j->act_sum,
                j->row_scales[p] + (size_t)nb * VLEN,
                j->bias[p] ? (j->bias[p] + (size_t)nb * VLEN) : NULL,
                j->y_out[p] + (size_t)nb * VLEN, j->y_stride_f32[p],
                j->add_residual);
        }
    }
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 3c: Native Block-32 Q4_0 (W4A8) GEMV & Batched GEMM
 *
 * Weight layout (HLLM_DTYPE_Q4_0_HVX128, lossless repack of GGML_TYPE_Q4_0):
 *   Outer [N/128] row blocks, inner [K/32] K-tiles.
 *   Each (nb, kt) tile = 20 HVX vectors (2,560 bytes, 128B aligned):
 *     - vecs [0..15]:  4 sub-blocks of 32 rows x 4 packed vectors (8 K-cols/vec:
 *                      lo nibble = cols 0..3, hi nibble = cols 4..7, u = q + 8 in 0..15)
 *                      in exact Q6_Vw_vrmpyacc_VwVubRb lane order (r*4 + c).
 *     - vecs [16..19]: 4 FP32 HVX vectors (128 block scales d for rows nb*128..+127).
 *
 * Activation quantization: per-32-element Q8_0 (matching llama.cpp Q4_0 x Q8_0).
 * Exact int32 identity: sum((u - 8) * a) = sum(u * a) + (-8 * sum(a)).
 * ============================================================================ */

#define Q4_TILE_VECS  20u
#define Q4_TILE_BYTES (Q4_TILE_VECS * VLEN) /* 2560 bytes per (128 rows x 32 cols) */
#define Q4_DMA_KTILES 64u                   /* 64 K-tiles = 2048 K-elems = 160 KB/DMA */

static inline int32_t hvx_hsum_i32(HVX_Vector v) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 64));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    return Q6_R_vextract_VR(v, 0);
}

static inline void hvx_quant_act_q8_32_slice(
    const float * restrict x,
    int8_t      * restrict q_out,
    float       * restrict sc_out,
    int32_t     * restrict neg8_out,
    uint32_t b0,
    uint32_t b1)
{
    const HVX_Vector v_abs = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_lo  = vsplat_f32(-127.0f);
    const HVX_Vector v_hi  = vsplat_f32(127.0f);
    const HVX_Vector *vx   = (const HVX_Vector *)x;
    HVX_Vector       *vq   = (HVX_Vector *)q_out;

    for (uint32_t b = b0; b < b1; b++) {
        HVX_Vector w[4];
        for (uint32_t k = 0; k < 4u; k++) {
            uint32_t kt = b * 4u + k;
            HVX_Vector v = vx[kt];
            float am = hvx_hmax_f32(Q6_V_vand_VV(v, v_abs));
            if (am <= 1e-8f) {
                sc_out[kt]   = 0.0f;
                neg8_out[kt] = 0;
                w[k]         = Q6_V_vzero();
            } else {
                sc_out[kt] = am * (1.0f / 127.0f);
                HVX_Vector f = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v, vsplat_f32(127.0f / am)));
                f = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, f));
                w[k] = hvx_round_f32_to_i32(f);
                neg8_out[kt] = -8 * hvx_hsum_i32(w[k]);
            }
        }
        HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(w[1], w[0]);
        HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(w[3], w[2]);
        vq[b] = Q6_Vb_vpack_VhVh_sat(h23, h01);
    }
}

static inline void hvx_q4_gemv_accum_tiles(
    const HVX_Vector * restrict tile_v,
    uint32_t n_tiles,
    const int32_t * restrict act32,
    const float   * restrict act_scales,
    const int32_t * restrict neg8_sum,
    HVX_Vector *y0, HVX_Vector *y1, HVX_Vector *y2, HVX_Vector *y3)
{
    const HVX_Vector v0f = Q6_Vb_vsplat_R(0x0F);
    HVX_Vector q0 = *y0, q1 = *y1, q2 = *y2, q3 = *y3;

    for (uint32_t t = 0; t < n_tiles; t++) {
        const HVX_Vector *tv  = tile_v + (size_t)t * Q4_TILE_VECS;
        const HVX_Vector *ws  = tv + 16u;
        const int32_t    *a   = act32 + (size_t)t * 8u;
        const HVX_Vector v_as = vsplat_f32(act_scales[t]);
        const HVX_Vector v_z  = Q6_V_vsplat_R(neg8_sum[t]);

        HVX_Vector c0 = v_z, c1 = v_z, c2 = v_z, c3 = v_z;
        for (uint32_t g = 0; g < 4u; g++) {
            int32_t a_lo = a[2u * g + 0u];
            int32_t a_hi = a[2u * g + 1u];
            HVX_Vector p0 = tv[0u  + g];
            HVX_Vector p1 = tv[4u  + g];
            HVX_Vector p2 = tv[8u  + g];
            HVX_Vector p3 = tv[12u + g];

            c0 = Q6_Vw_vrmpyacc_VwVubRb(c0, Q6_V_vand_VV(p0, v0f), a_lo);
            c1 = Q6_Vw_vrmpyacc_VwVubRb(c1, Q6_V_vand_VV(p1, v0f), a_lo);
            c2 = Q6_Vw_vrmpyacc_VwVubRb(c2, Q6_V_vand_VV(p2, v0f), a_lo);
            c3 = Q6_Vw_vrmpyacc_VwVubRb(c3, Q6_V_vand_VV(p3, v0f), a_lo);

            c0 = Q6_Vw_vrmpyacc_VwVubRb(c0, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p0, 4), v0f), a_hi);
            c1 = Q6_Vw_vrmpyacc_VwVubRb(c1, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p1, 4), v0f), a_hi);
            c2 = Q6_Vw_vrmpyacc_VwVubRb(c2, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p2, 4), v0f), a_hi);
            c3 = Q6_Vw_vrmpyacc_VwVubRb(c3, Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p3, 4), v0f), a_hi);
        }

        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws[0], v_as));
        HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws[1], v_as));
        HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws[2], v_as));
        HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws[3], v_as));

        q0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c0), s0));
        q1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c1), s1));
        q2 = Q6_Vqf32_vadd_Vqf32Vqf32(q2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c2), s2));
        q3 = Q6_Vqf32_vadd_Vqf32Vqf32(q3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c3), s3));
    }

    *y0 = q0; *y1 = q1; *y2 = q2; *y3 = q3;
}

static inline void hvx_q4_store_128_f32(
    HVX_Vector y0, HVX_Vector y1, HVX_Vector y2, HVX_Vector y3,
    const float * restrict bias,
    float       * restrict y_out,
    int add_residual)
{
    HVX_Vector f0 = Q6_Vsf_equals_Vqf32(y0);
    HVX_Vector f1 = Q6_Vsf_equals_Vqf32(y1);
    HVX_Vector f2 = Q6_Vsf_equals_Vqf32(y2);
    HVX_Vector f3 = Q6_Vsf_equals_Vqf32(y3);
    if (bias) {
        const HVX_Vector *vb = (const HVX_Vector *)bias;
        f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(f0, vb[0]));
        f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(f1, vb[1]));
        f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(f2, vb[2]));
        f3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(f3, vb[3]));
    }
    HVX_Vector *vd = (HVX_Vector *)y_out;
    if (add_residual) {
        f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd[0], f0));
        f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd[1], f1));
        f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd[2], f2));
        f3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd[3], f3));
    }
    vd[0] = f0; vd[1] = f1; vd[2] = f2; vd[3] = f3;
}

typedef struct fused_q4_gemv_job {
    hexrt_llm_ctx_t *ctx;
    const float     *x_f32;
    int8_t          *act_i8;
    float           *act_scales;
    int32_t         *neg8_sum;
    uint32_t         n_projs;
    const uint8_t   *W[3];
    const float     *bias[3];
    float           *y_out[3];
    uint32_t         n_blocks[3];
    uint32_t         K;
    int              add_residual;
    inline_barrier_t bar;
    uint64_t         quant_us;
} fused_q4_gemv_job_t;

__attribute__((noinline))
static void hvx_fused_q4_gemv_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    fused_q4_gemv_job_t *j = (fused_q4_gemv_job_t *)arg;
    uint32_t total_blocks = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) total_blocks += j->n_blocks[p];

    const uint32_t base    = total_blocks / n_threads;
    const uint32_t rem     = total_blocks % n_threads;
    const uint32_t g_start = tid * base + (tid < rem ? tid : rem);
    const uint32_t g_end   = g_start + base + (tid < rem ? 1u : 0u);

    typedef struct { uint32_t p, nb, nb_end; } q4_seg_t;
    q4_seg_t segs[3];
    uint32_t n_segs = 0, p_off = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) {
        uint32_t p_end = p_off + j->n_blocks[p];
        uint32_t s = (g_start > p_off) ? g_start : p_off;
        uint32_t e = (g_end   < p_end) ? g_end   : p_end;
        if (s < e) {
            segs[n_segs].p = p; segs[n_segs].nb = s - p_off; segs[n_segs].nb_end = e - p_off;
            n_segs++;
        }
        p_off = p_end;
    }

    const uint32_t n_kt      = j->K / 32u;
    const size_t   blk_bytes = (size_t)n_kt * Q4_TILE_BYTES;
    hexrt_llm_ctx_t *ctx     = j->ctx;
    uint32_t max_kt_dma      = (ctx && tid < MAX_WORKERS) ? (uint32_t)(ctx->dma_slot_bytes / Q4_TILE_BYTES) : 0u;
    if (max_kt_dma > Q4_DMA_KTILES) max_kt_dma = Q4_DMA_KTILES;
    const int use_dma        = (n_segs > 0 && max_kt_dma >= 16u);
    const uint32_t kchunk    = use_dma ? ((n_kt < max_kt_dma) ? n_kt : max_kt_dma) : n_kt;

    /* Start first DMA transfer while 4 threads quantize x_f32 -> Q8_0 in parallel! */
    if (use_dma) {
        uint32_t first_nt = (n_kt < kchunk) ? n_kt : kchunk;
        hex_dmstart(ctx->dma_desc[tid][0], ctx->dma_buf[tid][0],
                    j->W[segs[0].p] + (size_t)segs[0].nb * blk_bytes,
                    first_nt * Q4_TILE_BYTES);
    }

    uint64_t tq0 = (tid == 0) ? qtimer_us() : 0;
    const uint32_t n128 = j->K / 128u;
    const uint32_t b_per = (n128 + n_threads - 1u) / n_threads;
    const uint32_t b0 = tid * b_per;
    uint32_t b1 = b0 + b_per;
    if (b1 > n128) b1 = n128;
    if (b0 < b1) {
        hvx_quant_act_q8_32_slice(j->x_f32, j->act_i8, j->act_scales, j->neg8_sum, b0, b1);
    }
    inline_barrier_wait(&j->bar, n_threads);
    if (tid == 0) j->quant_us = qtimer_us() - tq0;

    if (n_segs == 0) return;

    const int32_t *act32 = (const int32_t *)j->act_i8;

    if (use_dma) {
        uint8_t *buf[2] = { ctx->dma_buf[tid][0], ctx->dma_buf[tid][1] };
        hex_dma_desc_1d_t *desc[2] = { ctx->dma_desc[tid][0], ctx->dma_desc[tid][1] };
        uint32_t si = 0, nb = segs[0].nb, kt = 0, slot = 0;
        uint32_t cur_nt = (n_kt < kchunk) ? n_kt : kchunk;
        HVX_Vector y0 = Q6_V_vzero(), y1 = Q6_V_vzero(), y2 = Q6_V_vzero(), y3 = Q6_V_vzero();

        hex_dmwait();
        for (;;) {
            uint32_t next_si = si, next_nb = nb, next_kt = kt + cur_nt;
            if (next_kt >= n_kt) {
                next_kt = 0;
                next_nb++;
                if (next_nb >= segs[next_si].nb_end) {
                    next_si++;
                    if (next_si < n_segs) next_nb = segs[next_si].nb;
                }
            }
            uint32_t next_nt = 0;
            if (next_si < n_segs) {
                uint32_t rem_kt = n_kt - next_kt;
                next_nt = (rem_kt < kchunk) ? rem_kt : kchunk;
                hex_dmstart(desc[slot ^ 1], buf[slot ^ 1],
                            j->W[segs[next_si].p] + (size_t)next_nb * blk_bytes + (size_t)next_kt * Q4_TILE_BYTES,
                            next_nt * Q4_TILE_BYTES);
            }

            hvx_q4_gemv_accum_tiles(
                (const HVX_Vector *)buf[slot], cur_nt,
                act32 + (size_t)kt * 8u, j->act_scales + kt, j->neg8_sum + kt,
                &y0, &y1, &y2, &y3);

            if (kt + cur_nt >= n_kt) {
                uint32_t cur_p = segs[si].p;
                hvx_q4_store_128_f32(
                    y0, y1, y2, y3,
                    j->bias[cur_p] ? (j->bias[cur_p] + (size_t)nb * VLEN) : NULL,
                    j->y_out[cur_p] + (size_t)nb * VLEN, j->add_residual);
                y0 = Q6_V_vzero(); y1 = Q6_V_vzero(); y2 = Q6_V_vzero(); y3 = Q6_V_vzero();
            }

            if (next_nt == 0) break;
            hex_dmwait();
            si = next_si; nb = next_nb; kt = next_kt; cur_nt = next_nt; slot ^= 1u;
        }
        return;
    }

    for (uint32_t si = 0; si < n_segs; si++) {
        uint32_t p = segs[si].p;
        for (uint32_t nb = segs[si].nb; nb < segs[si].nb_end; nb++) {
            const HVX_Vector *tv = (const HVX_Vector *)(j->W[p] + (size_t)nb * blk_bytes);
            if (nb + 1u < segs[si].nb_end) {
                hex_l2fetch_bytes(j->W[p] + (size_t)(nb + 1u) * blk_bytes, blk_bytes > 65536u ? 65536u : blk_bytes);
            }
            HVX_Vector y0 = Q6_V_vzero(), y1 = Q6_V_vzero(), y2 = Q6_V_vzero(), y3 = Q6_V_vzero();
            hvx_q4_gemv_accum_tiles(tv, n_kt, act32, j->act_scales, j->neg8_sum, &y0, &y1, &y2, &y3);
            hvx_q4_store_128_f32(
                y0, y1, y2, y3,
                j->bias[p] ? (j->bias[p] + (size_t)nb * VLEN) : NULL,
                j->y_out[p] + (size_t)nb * VLEN, j->add_residual);
        }
    }
}

/* Dual-issue batched multi-token (M=2..32) Q4_0 GEMM:
 * Unpacks each 32-K Q4_0 tile ONCE into 32 Vub vectors in VTCM, then calls our
 * 4-token register-blocked vrmpy_u8_accum_4tok/2tok/1tok across all M tokens!
 * 100% bit-exact with M=1 Q4_0 x Q8_0 decode! */
typedef struct q4_gemm_batch_job {
    hexrt_llm_ctx_t *ctx;
    uint8_t         *dma_buf[MAX_WORKERS][2];
    HVX_Vector      *w_tile[MAX_WORKERS];   /* 32 HVX vectors (4 KB) per thread */
    HVX_Vector      *y_qf[MAX_WORKERS];     /* [MAX_BATCH_M * 4] Vqf32 accumulators in VTCM */
    size_t           dma_slot_bytes;
    const float     *x_in;
    size_t           x_stride_f32;
    const float     *norm_w;
    float           *x_norm_out;
    float            rms_norm_eps;
    int8_t          *act_i8;                /* [M, K] */
    float           *act_scales;            /* [M, K/32] */
    int32_t         *neg8_sum;              /* [M, K/32] */
    uint32_t         M;
    uint32_t         n_projs;
    const uint8_t   *W[3];
    const float     *bias[3];
    float           *y_out[3];
    size_t           y_stride_f32[3];
    uint32_t         n_blocks[3];
    uint32_t         K;
    int              add_residual;
    inline_barrier_t bar;
    uint64_t         prep_us;
} q4_gemm_batch_job_t;

/* Zero-spill, zero-hazard 4-token x 2-subblock (64-row) Q4_0 batched GEMM:
 *   - 4 tokens x 2 sub-blocks keeps y00..y31 (8 regs) + c00..c31 (8 regs) + temps (6 regs) = 22/32 HVX regs
 *   - Only 4 token pointer sets -> fits cleanly in scalar R0..R31 (ZERO scalar spills!)
 *   - Interleaves sb0 and sb1 inside g=0..3 -> 8 independent vrmpy accumulators (ZERO latency stalls!)
 *   - 100% bit-exact with M=1 Q4_0 x Q8_0 decode! */
__attribute__((noinline))
static void hvx_q4_batch_accum_tiles(
    const HVX_Vector * restrict tile_v,
    uint32_t n_tiles,
    uint32_t kt_base,
    uint32_t n_kt_total,
    uint32_t M,
    HVX_Vector * restrict u_tile,
    HVX_Vector * restrict y_qf,
    const int32_t * restrict act32_base,
    const float   * restrict act_scales_base,
    const int32_t * restrict neg8_base)
{
    (void)u_tile;
    const HVX_Vector v0f = Q6_Vb_vsplat_R(0x0F);
    const size_t a32_stride = (size_t)n_kt_total * 8u;

    uint32_t m = 0;
    for (; m + 4u <= M; m += 4u) {
        const int32_t *a0_b = act32_base + (size_t)(m + 0u) * a32_stride + (size_t)kt_base * 8u;
        const int32_t *a1_b = act32_base + (size_t)(m + 1u) * a32_stride + (size_t)kt_base * 8u;
        const int32_t *a2_b = act32_base + (size_t)(m + 2u) * a32_stride + (size_t)kt_base * 8u;
        const int32_t *a3_b = act32_base + (size_t)(m + 3u) * a32_stride + (size_t)kt_base * 8u;
        const float   *s0_b = act_scales_base + (size_t)(m + 0u) * n_kt_total + kt_base;
        const float   *s1_b = act_scales_base + (size_t)(m + 1u) * n_kt_total + kt_base;
        const float   *s2_b = act_scales_base + (size_t)(m + 2u) * n_kt_total + kt_base;
        const float   *s3_b = act_scales_base + (size_t)(m + 3u) * n_kt_total + kt_base;
        const int32_t *z0_b = neg8_base + (size_t)(m + 0u) * n_kt_total + kt_base;
        const int32_t *z1_b = neg8_base + (size_t)(m + 1u) * n_kt_total + kt_base;
        const int32_t *z2_b = neg8_base + (size_t)(m + 2u) * n_kt_total + kt_base;
        const int32_t *z3_b = neg8_base + (size_t)(m + 3u) * n_kt_total + kt_base;

        for (uint32_t pair = 0; pair < 2u; pair++) {
            const uint32_t sb0 = pair * 2u;
            const uint32_t sb1 = sb0 + 1u;

            HVX_Vector y00 = y_qf[(size_t)(m + 0u) * 4u + sb0];
            HVX_Vector y10 = y_qf[(size_t)(m + 1u) * 4u + sb0];
            HVX_Vector y20 = y_qf[(size_t)(m + 2u) * 4u + sb0];
            HVX_Vector y30 = y_qf[(size_t)(m + 3u) * 4u + sb0];
            HVX_Vector y01 = y_qf[(size_t)(m + 0u) * 4u + sb1];
            HVX_Vector y11 = y_qf[(size_t)(m + 1u) * 4u + sb1];
            HVX_Vector y21 = y_qf[(size_t)(m + 2u) * 4u + sb1];
            HVX_Vector y31 = y_qf[(size_t)(m + 3u) * 4u + sb1];

            for (uint32_t t = 0; t < n_tiles; t++) {
                const HVX_Vector *tv  = tile_v + (size_t)t * Q4_TILE_VECS;
                const HVX_Vector *wb0 = tv + sb0 * 4u;
                const HVX_Vector *wb1 = tv + sb1 * 4u;
                const int32_t *a0 = a0_b + (size_t)t * 8u;
                const int32_t *a1 = a1_b + (size_t)t * 8u;
                const int32_t *a2 = a2_b + (size_t)t * 8u;
                const int32_t *a3 = a3_b + (size_t)t * 8u;

                HVX_Vector c00 = Q6_V_vsplat_R(z0_b[t]);
                HVX_Vector c10 = Q6_V_vsplat_R(z1_b[t]);
                HVX_Vector c20 = Q6_V_vsplat_R(z2_b[t]);
                HVX_Vector c30 = Q6_V_vsplat_R(z3_b[t]);
                HVX_Vector c01 = c00, c11 = c10, c21 = c20, c31 = c30;

                for (uint32_t g = 0; g < 4u; g++) {
                    int32_t r0l = a0[2u * g + 0u], r1l = a1[2u * g + 0u];
                    int32_t r2l = a2[2u * g + 0u], r3l = a3[2u * g + 0u];
                    HVX_Vector p0   = wb0[g];
                    HVX_Vector p1   = wb1[g];
                    HVX_Vector vlo0 = Q6_V_vand_VV(p0, v0f);
                    HVX_Vector vlo1 = Q6_V_vand_VV(p1, v0f);

                    c00 = Q6_Vw_vrmpyacc_VwVubRb(c00, vlo0, r0l);
                    c01 = Q6_Vw_vrmpyacc_VwVubRb(c01, vlo1, r0l);
                    c10 = Q6_Vw_vrmpyacc_VwVubRb(c10, vlo0, r1l);
                    c11 = Q6_Vw_vrmpyacc_VwVubRb(c11, vlo1, r1l);
                    c20 = Q6_Vw_vrmpyacc_VwVubRb(c20, vlo0, r2l);
                    c21 = Q6_Vw_vrmpyacc_VwVubRb(c21, vlo1, r2l);
                    c30 = Q6_Vw_vrmpyacc_VwVubRb(c30, vlo0, r3l);
                    c31 = Q6_Vw_vrmpyacc_VwVubRb(c31, vlo1, r3l);

                    int32_t r0h = a0[2u * g + 1u], r1h = a1[2u * g + 1u];
                    int32_t r2h = a2[2u * g + 1u], r3h = a3[2u * g + 1u];
                    HVX_Vector vhi0 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p0, 4), v0f);
                    HVX_Vector vhi1 = Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p1, 4), v0f);

                    c00 = Q6_Vw_vrmpyacc_VwVubRb(c00, vhi0, r0h);
                    c01 = Q6_Vw_vrmpyacc_VwVubRb(c01, vhi1, r0h);
                    c10 = Q6_Vw_vrmpyacc_VwVubRb(c10, vhi0, r1h);
                    c11 = Q6_Vw_vrmpyacc_VwVubRb(c11, vhi1, r1h);
                    c20 = Q6_Vw_vrmpyacc_VwVubRb(c20, vhi0, r2h);
                    c21 = Q6_Vw_vrmpyacc_VwVubRb(c21, vhi1, r2h);
                    c30 = Q6_Vw_vrmpyacc_VwVubRb(c30, vhi0, r3h);
                    c31 = Q6_Vw_vrmpyacc_VwVubRb(c31, vhi1, r3h);
                }

                HVX_Vector ws0 = tv[16u + sb0];
                HVX_Vector ws1 = tv[16u + sb1];
                HVX_Vector vs0 = vsplat_f32(s0_b[t]);
                HVX_Vector vs1 = vsplat_f32(s1_b[t]);
                HVX_Vector vs2 = vsplat_f32(s2_b[t]);
                HVX_Vector vs3 = vsplat_f32(s3_b[t]);

                y00 = Q6_Vqf32_vadd_Vqf32Vqf32(y00, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c00), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws0, vs0))));
                y01 = Q6_Vqf32_vadd_Vqf32Vqf32(y01, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c01), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws1, vs0))));
                y10 = Q6_Vqf32_vadd_Vqf32Vqf32(y10, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c10), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws0, vs1))));
                y11 = Q6_Vqf32_vadd_Vqf32Vqf32(y11, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c11), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws1, vs1))));
                y20 = Q6_Vqf32_vadd_Vqf32Vqf32(y20, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c20), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws0, vs2))));
                y21 = Q6_Vqf32_vadd_Vqf32Vqf32(y21, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c21), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws1, vs2))));
                y30 = Q6_Vqf32_vadd_Vqf32Vqf32(y30, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c30), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws0, vs3))));
                y31 = Q6_Vqf32_vadd_Vqf32Vqf32(y31, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(c31), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws1, vs3))));
            }

            y_qf[(size_t)(m + 0u) * 4u + sb0] = y00;
            y_qf[(size_t)(m + 1u) * 4u + sb0] = y10;
            y_qf[(size_t)(m + 2u) * 4u + sb0] = y20;
            y_qf[(size_t)(m + 3u) * 4u + sb0] = y30;
            y_qf[(size_t)(m + 0u) * 4u + sb1] = y01;
            y_qf[(size_t)(m + 1u) * 4u + sb1] = y11;
            y_qf[(size_t)(m + 2u) * 4u + sb1] = y21;
            y_qf[(size_t)(m + 3u) * 4u + sb1] = y31;
        }
    }

    for (; m < M; m++) {
        HVX_Vector *ym = y_qf + (size_t)m * 4u;
        HVX_Vector y0 = ym[0], y1 = ym[1], y2 = ym[2], y3 = ym[3];
        hvx_q4_gemv_accum_tiles(
            tile_v, n_tiles,
            act32_base + (size_t)m * a32_stride + (size_t)kt_base * 8u,
            act_scales_base + (size_t)m * n_kt_total + kt_base,
            neg8_base + (size_t)m * n_kt_total + kt_base,
            &y0, &y1, &y2, &y3);
        ym[0] = y0; ym[1] = y1; ym[2] = y2; ym[3] = y3;
    }
}

__attribute__((noinline))
static void hvx_q4_gemm_batch_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    q4_gemm_batch_job_t *j = (q4_gemm_batch_job_t *)arg;
    const uint32_t M    = j->M;
    const uint32_t K    = j->K;
    const uint32_t n_kt = K / 32u;
    const uint32_t n128 = K / 128u;
    const size_t blk_bytes = (size_t)n_kt * Q4_TILE_BYTES;

    uint32_t total_blocks = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) total_blocks += j->n_blocks[p];
    const uint32_t base    = total_blocks / n_threads;
    const uint32_t rem     = total_blocks % n_threads;
    const uint32_t g_start = tid * base + (tid < rem ? tid : rem);
    const uint32_t g_end   = g_start + base + (tid < rem ? 1u : 0u);

    typedef struct { uint32_t p, nb, nb_end; } q4b_seg_t;
    q4b_seg_t segs[3];
    uint32_t n_segs = 0, p_off = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) {
        uint32_t p_end = p_off + j->n_blocks[p];
        uint32_t s = (g_start > p_off) ? g_start : p_off;
        uint32_t e = (g_end   < p_end) ? g_end   : p_end;
        if (s < e) {
            segs[n_segs].p = p; segs[n_segs].nb = s - p_off; segs[n_segs].nb_end = e - p_off;
            n_segs++;
        }
        p_off = p_end;
    }

    hexrt_llm_ctx_t *ctx = j->ctx;
    uint32_t max_kt_dma = (tid < MAX_WORKERS) ? (uint32_t)(j->dma_slot_bytes / Q4_TILE_BYTES) : 0u;
    if (max_kt_dma > Q4_DMA_KTILES) max_kt_dma = Q4_DMA_KTILES;
    const int use_dma = (n_segs > 0 && ctx && max_kt_dma >= 16u);
    const uint32_t kchunk = use_dma ? ((n_kt < max_kt_dma) ? n_kt : max_kt_dma) : n_kt;

    if (use_dma) {
        uint32_t first_nt = (n_kt < kchunk) ? n_kt : kchunk;
        hex_dmstart(ctx->dma_desc[tid][0], j->dma_buf[tid][0],
                    j->W[segs[0].p] + (size_t)segs[0].nb * blk_bytes,
                    first_nt * Q4_TILE_BYTES);
    }

    uint64_t tp0 = (tid == 0) ? qtimer_us() : 0;
    for (uint32_t m = tid; m < M; m += n_threads) {
        const float *xm = j->x_in + (size_t)m * j->x_stride_f32;
        const float *src = xm;
        if (j->norm_w) {
            float *dst = j->x_norm_out + (size_t)m * K;
            hvx_rmsnorm_f32(xm, j->norm_w, dst, K, j->rms_norm_eps);
            src = dst;
        }
        hvx_quant_act_q8_32_slice(
            src,
            j->act_i8 + (size_t)m * K,
            j->act_scales + (size_t)m * n_kt,
            j->neg8_sum + (size_t)m * n_kt,
            0u, n128);
    }
    inline_barrier_wait(&j->bar, n_threads);
    if (tid == 0) j->prep_us = qtimer_us() - tp0;

    if (n_segs == 0) return;

    const int32_t *act32_base = (const int32_t *)j->act_i8;
    HVX_Vector *u_tile = j->w_tile[tid];
    HVX_Vector *y_qf   = j->y_qf[tid];

    if (use_dma) {
        uint8_t *buf[2] = { j->dma_buf[tid][0], j->dma_buf[tid][1] };
        hex_dma_desc_1d_t *desc[2] = { ctx->dma_desc[tid][0], ctx->dma_desc[tid][1] };
        uint32_t si = 0, nb = segs[0].nb, kt = 0, slot = 0;
        uint32_t cur_nt = (n_kt < kchunk) ? n_kt : kchunk;
        memset(y_qf, 0, (size_t)M * 4u * VLEN);

        hex_dmwait();
        for (;;) {
            uint32_t next_si = si, next_nb = nb, next_kt = kt + cur_nt;
            if (next_kt >= n_kt) {
                next_kt = 0;
                next_nb++;
                if (next_nb >= segs[next_si].nb_end) {
                    next_si++;
                    if (next_si < n_segs) next_nb = segs[next_si].nb;
                }
            }
            uint32_t next_nt = 0;
            if (next_si < n_segs) {
                uint32_t rem_kt = n_kt - next_kt;
                next_nt = (rem_kt < kchunk) ? rem_kt : kchunk;
                hex_dmstart(desc[slot ^ 1], buf[slot ^ 1],
                            j->W[segs[next_si].p] + (size_t)next_nb * blk_bytes + (size_t)next_kt * Q4_TILE_BYTES,
                            next_nt * Q4_TILE_BYTES);
            }

            hvx_q4_batch_accum_tiles(
                (const HVX_Vector *)buf[slot], cur_nt, kt, n_kt, M,
                u_tile, y_qf, act32_base, j->act_scales, j->neg8_sum);

            if (kt + cur_nt >= n_kt) {
                uint32_t cur_p = segs[si].p;
                const float *my_b = j->bias[cur_p] ? (j->bias[cur_p] + (size_t)nb * VLEN) : NULL;
                for (uint32_t m = 0; m < M; m++) {
                    HVX_Vector *ym = y_qf + (size_t)m * 4u;
                    hvx_q4_store_128_f32(
                        ym[0], ym[1], ym[2], ym[3], my_b,
                        j->y_out[cur_p] + (size_t)m * j->y_stride_f32[cur_p] + (size_t)nb * VLEN,
                        j->add_residual);
                }
                memset(y_qf, 0, (size_t)M * 4u * VLEN);
            }

            if (next_nt == 0) break;
            hex_dmwait();
            si = next_si; nb = next_nb; kt = next_kt; cur_nt = next_nt; slot ^= 1u;
        }
        return;
    }

    for (uint32_t si = 0; si < n_segs; si++) {
        uint32_t p = segs[si].p;
        for (uint32_t nb = segs[si].nb; nb < segs[si].nb_end; nb++) {
            memset(y_qf, 0, (size_t)M * 4u * VLEN);
            hvx_q4_batch_accum_tiles(
                (const HVX_Vector *)(j->W[p] + (size_t)nb * blk_bytes), n_kt, 0u, n_kt, M,
                u_tile, y_qf, act32_base, j->act_scales, j->neg8_sum);
            const float *my_b = j->bias[p] ? (j->bias[p] + (size_t)nb * VLEN) : NULL;
            for (uint32_t m = 0; m < M; m++) {
                HVX_Vector *ym = y_qf + (size_t)m * 4u;
                hvx_q4_store_128_f32(
                    ym[0], ym[1], ym[2], ym[3], my_b,
                    j->y_out[p] + (size_t)m * j->y_stride_f32[p] + (size_t)nb * VLEN,
                    j->add_residual);
            }
        }
    }
}

/* ============================================================================
 * Bare-Metal Hexagon v73 HMX W8A8 (64x32x64 Systolic Array) Batched Prefill Engine
 *   - Pure native ARM64 LLVM 22 build via exact Hexagon v73 HMX machine words (ZERO QAIRT!)
 *   - 64-token x 64-column double-accumulator HMX matmul over unpacked signed int8 {-1,0,+1,+2}
 *   - 4-thread HVX double-buffered User-DMA + 2-bit->HMX unpack + scale/bias + FP32 epilogue
 *   - Automatic fallback to dual-issue HVX vrmpy if HMX is unavailable
 * ============================================================================ */

#define HMX_MAX_BATCH_M    64u
#define HMX_MAX_GRP_TILES  80u   /* 80 K-tiles = 2560 K-elems: 1 group for d=2560, 3x72 for ff=6912 */
#define Q4_HMX_GRP_TILES   32u   /* 32 K-tiles = 1024 K-elems: 1 HMX deep burst, 640 KB double-buf DMA */
#define HMX_TILE_SIZE      2048u
#define HMX_WT_TILE_SIZE   1024u
#define HMX_BIAS_BANK_SIZE 256u

static inline size_t align256(size_t n)  { return (n + 255u)  & ~(size_t)255u;  }
static inline size_t align2048(size_t n) { return (n + 2047u) & ~(size_t)2047u; }

/* Signed 2-bit code {0,1,2,3} -> int8 {0, +1, -1, +2} tables for Q6_Vb_vlut32_VbVbI(..., 0) */
static const int8_t k_w2s_tbl_lo[128] __attribute__((aligned(128))) = {
    0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,
    0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,
    0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,
    0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,  0,0, 1,1, -1,-1, 2,2,
};

static const int8_t k_w2s_tbl_hi[128] __attribute__((aligned(128))) = {
    0,0, 0,0, 0,0, 0,0,  1,1, 1,1, 1,1, 1,1,  -1,-1,-1,-1,-1,-1,-1,-1,  2,2, 2,2, 2,2, 2,2,
    0,0, 0,0, 0,0, 0,0,  1,1, 1,1, 1,1, 1,1,  -1,-1,-1,-1,-1,-1,-1,-1,  2,2, 2,2, 2,2, 2,2,
    0,0, 0,0, 0,0, 0,0,  1,1, 1,1, 1,1, 1,1,  -1,-1,-1,-1,-1,-1,-1,-1,  2,2, 2,2, 2,2, 2,2,
    0,0, 0,0, 0,0, 0,0,  1,1, 1,1, 1,1, 1,1,  -1,-1,-1,-1,-1,-1,-1,-1,  2,2, 2,2, 2,2, 2,2,
};

/* Exact Hexagon v73 HMX W8A8 instruction wrappers (packet-boundary safe .word encodings) */
static inline void hmx_v73_clracc_int(void) {
    asm volatile(".word 0xa6e0c011\n" ::: "memory"); /* mxclracc */
}

static inline void hmx_v73_load_mpy_deep_u8_s8_cm_64c(
    const void *act, uint32_t a_rng, const void *wt, uint32_t w_rng)
{
    register uint32_t r0 asm("r0") = (uint32_t)(uintptr_t)act;
    register uint32_t r1 asm("r1") = a_rng;
    register uint32_t r2 asm("r2") = (uint32_t)(uintptr_t)wt;
    register uint32_t r3 asm("r3") = w_rng;
    asm volatile(
        ".word 0x920041e1\n" /* { activation.ub = mxmem(r0, r1):deep:cm */
        ".word 0x9202e3e8\n" /*   weight.b      = mxmem(r2, r3):deep }  */
        :: "r"(r0), "r"(r1), "r"(r2), "r"(r3) : "memory");
}

static inline void hmx_v73_load_bias_bank0(const void *addr) {
    register uint32_t r0 asm("r0") = ((uint32_t)(uintptr_t)addr) & ~255u;
    asm volatile(".word 0x9200c3fe\n" :: "r"(r0) : "memory"); /* bias = mxmem2(r0) */
}

static inline void hmx_v73_cvt_store_cm(uint32_t ctrl, void *out, uint32_t out_rng) {
    register uint32_t r0 asm("r0") = ctrl;
    register uint32_t r1 asm("r1") = (uint32_t)(uintptr_t)out;
    register uint32_t r2 asm("r2") = out_rng;
    asm volatile(
        ".word 0xa6e0d710\n" /* cvt.ub = acc(r0)       */
        ".word 0xa6e1c219\n" /* mxmem(r1, r2):cm = cvt */
        :: "r"(r0), "r"(r1), "r"(r2) : "memory");
}

/* Execute one 64-row x 64-col (2 paired 32-col tiles) HMX W8A8 matmul over n_k_tiles */
__attribute__((noinline))
static void hmx_v73_mpy_64c_pair(
    const uint8_t *act_base,
    const uint8_t *wt_pair_base,
    uint32_t       n_k_tiles,
    const uint8_t *bias_p_hi,
    const uint8_t *bias_p_lo,
    const uint8_t *bias_s_hi,
    const uint8_t *bias_s_lo,
    uint8_t       *out_p_hi,
    uint8_t       *out_p_lo,
    uint8_t       *out_s_hi,
    uint8_t       *out_s_lo)
{
    const uint32_t out_cm_rng = 0x7E0u;  /* 0x3Fu << 5 */
    const uint32_t cvt_hi     = 0x8001u; /* bank=0, retain_acc=1 */
    const uint32_t cvt_lo     = 0x8002u; /* bank=0, sat=1(wrap), retain_acc=0(clear+swap) */

    hmx_v73_clracc_int();
    for (uint32_t kt = 0; kt < n_k_tiles; kt += 32u) {
        uint32_t cnt = n_k_tiles - kt;
        if (cnt > 32u) cnt = 32u;
        uint32_t rng = 2048u * cnt - 1u;
        hmx_v73_load_mpy_deep_u8_s8_cm_64c(
            act_base     + (size_t)kt * HMX_TILE_SIZE, rng,
            wt_pair_base + (size_t)kt * HMX_TILE_SIZE, rng);
    }

    hmx_v73_load_bias_bank0(bias_p_hi);
    hmx_v73_cvt_store_cm(cvt_hi, out_p_hi, out_cm_rng);
    hmx_v73_load_bias_bank0(bias_p_lo);
    hmx_v73_cvt_store_cm(cvt_lo, out_p_lo, out_cm_rng);
    hmx_v73_load_bias_bank0(bias_s_hi);
    hmx_v73_cvt_store_cm(cvt_hi, out_s_hi, out_cm_rng);
    hmx_v73_load_bias_bank0(bias_s_lo);
    hmx_v73_cvt_store_cm(cvt_lo, out_s_lo, out_cm_rng);
}

/* Emit HMX W8A8 integer shift, zero-point bias banks, and effective FP32 column scales for 32 cols */
static inline void hmx_emit_bitnet_bias_32(
    HVX_Vector v_row_scale,
    HVX_Vector v_sum_w,
    HVX_Vector v_l1_w,
    float      * restrict dst_scales,
    HVX_Vector * restrict bias_out)
{
    HVX_Vector v_max_mag = Q6_Vw_vasl_VwR(v_l1_w, 7);
    HVX_Vector v_p       = Q6_Vw_vmax_VwVw(Q6_V_vzero(), Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(17), Q6_Vuw_vcl0_Vuw(v_max_mag)));
    HVX_Vector v_pow2    = Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(1), v_p);
    HVX_Vector v_rnd     = Q6_Vw_vasr_VwR(v_pow2, 1);
    HVX_Vector v_ib      = Q6_Vw_vsub_VwVw(
        Q6_Vw_vadd_VwVw(Q6_Vw_vasl_VwVw(Q6_V_vsplat_R(32768), v_p), v_rnd),
        Q6_Vw_vasl_VwR(v_sum_w, 7));

    *(HVX_Vector *)dst_scales = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_row_scale, Q6_Vsf_equals_Vw(v_pow2)));

    HVX_Vector v_exp_hi = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(16), v_p);
    HVX_Vector v_exp_lo = Q6_Vw_vsub_VwVw(Q6_V_vsplat_R(24), v_p);
    bias_out[0] = Q6_Vw_vasl_VwR(v_exp_hi, 10);
    bias_out[1] = v_ib;
    bias_out[2] = Q6_Vw_vasl_VwR(v_exp_lo, 10);
    bias_out[3] = v_ib;
}

/* Unpack 128-row 2-bit weight slice (n_kt K-tiles = 8*n_kt kg vectors) directly into
 * 2 paired 64-col HMX weight.b:deep buffers + 4 bias banks + 4 scaled FP32 row_scale vectors. */
__attribute__((noinline))
static void hvx_unpack_2bit_block_to_hmx(
    const HVX_Vector * restrict wa,
    uint8_t          * restrict wt_dst,     /* 2 * n_kt * 2048 B (pair0, pair1), 2048B-aligned */
    uint8_t          * restrict bias_dst,   /* 4 * 512 B, 256B-aligned */
    float            * restrict dscales_dst,/* 128 floats */
    const float      * restrict row_scales, /* 128 floats */
    uint32_t                    n_kt)
{
    const HVX_Vector mask    = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector tlo     = *(const HVX_Vector *)k_w2s_tbl_lo;
    const HVX_Vector thi     = *(const HVX_Vector *)k_w2s_tbl_hi;
    const HVX_Vector v_ones  = Q6_Vb_vsplat_R(1);
    const HVX_Vector vzero   = Q6_V_vzero();

    HVX_Vector sw0 = vzero, sw1 = vzero, sw2 = vzero, sw3 = vzero;
    HVX_Vector l10 = vzero, l11 = vzero, l12 = vzero, l13 = vzero;

    HVX_Vector *pair0 = (HVX_Vector *)wt_dst;
    HVX_Vector *pair1 = (HVX_Vector *)(wt_dst + (size_t)n_kt * HMX_TILE_SIZE);

    for (uint32_t kt = 0; kt < n_kt; kt++) {
        HVX_Vector *p0_a = pair0 + (size_t)kt * 16u + 0u;
        HVX_Vector *p0_b = pair0 + (size_t)kt * 16u + 8u;
        HVX_Vector *p1_a = pair1 + (size_t)kt * 16u + 0u;
        HVX_Vector *p1_b = pair1 + (size_t)kt * 16u + 8u;
        const HVX_Vector *wak = wa + (size_t)kt * 8u;

        #pragma clang loop unroll_count(2)
        for (uint32_t s = 0; s < 8u; s++) {
            HVX_Vector v  = wak[s];
            HVX_Vector lo = Q6_V_vand_VV(v, mask);
            HVX_Vector hi = Q6_Vub_vlsr_VubR(v, 4);

            HVX_Vector d0 = Q6_Vb_vlut32_VbVbI(lo, tlo, 0);
            HVX_Vector d1 = Q6_Vb_vlut32_VbVbI(lo, thi, 0);
            HVX_Vector d2 = Q6_Vb_vlut32_VbVbI(hi, tlo, 0);
            HVX_Vector d3 = Q6_Vb_vlut32_VbVbI(hi, thi, 0);

            HVX_VectorPair p01 = Q6_W_vshuff_VVR(d1, d0, -1);
            HVX_VectorPair p23 = Q6_W_vshuff_VVR(d3, d2, -1);
            HVX_VectorPair q01 = Q6_W_vshuff_VVR(Q6_V_lo_W(p23), Q6_V_lo_W(p01), -2);
            HVX_VectorPair q23 = Q6_W_vshuff_VVR(Q6_V_hi_W(p23), Q6_V_hi_W(p01), -2);

            HVX_Vector w0 = Q6_V_lo_W(q01);
            HVX_Vector w1 = Q6_V_hi_W(q01);
            HVX_Vector w2 = Q6_V_lo_W(q23);
            HVX_Vector w3 = Q6_V_hi_W(q23);

            p0_a[s] = w0;
            p0_b[s] = w1;
            p1_a[s] = w2;
            p1_b[s] = w3;

            sw0 = Q6_Vw_vrmpyacc_VwVbVb(sw0, w0, v_ones);
            sw1 = Q6_Vw_vrmpyacc_VwVbVb(sw1, w1, v_ones);
            sw2 = Q6_Vw_vrmpyacc_VwVbVb(sw2, w2, v_ones);
            sw3 = Q6_Vw_vrmpyacc_VwVbVb(sw3, w3, v_ones);

            l10 = Q6_Vw_vrmpyacc_VwVubVb(l10, Q6_Vb_vabs_Vb(w0), v_ones);
            l11 = Q6_Vw_vrmpyacc_VwVubVb(l11, Q6_Vb_vabs_Vb(w1), v_ones);
            l12 = Q6_Vw_vrmpyacc_VwVubVb(l12, Q6_Vb_vabs_Vb(w2), v_ones);
            l13 = Q6_Vw_vrmpyacc_VwVubVb(l13, Q6_Vb_vabs_Vb(w3), v_ones);
        }
    }

    const HVX_Vector *vrs = (const HVX_Vector *)row_scales;
    hmx_emit_bitnet_bias_32(vrs[0], sw0, l10, dscales_dst + 0u,  (HVX_Vector *)(bias_dst + 0u * 512u));
    hmx_emit_bitnet_bias_32(vrs[1], sw1, l11, dscales_dst + 32u, (HVX_Vector *)(bias_dst + 1u * 512u));
    hmx_emit_bitnet_bias_32(vrs[2], sw2, l12, dscales_dst + 64u, (HVX_Vector *)(bias_dst + 2u * 512u));
    hmx_emit_bitnet_bias_32(vrs[3], sw3, l13, dscales_dst + 96u, (HVX_Vector *)(bias_dst + 3u * 512u));
}

/* Unpack 128-row block-32 Q4_0 weight slice (n_kt <= 32 tiles, 2560 B/tile) directly into
 * 2 paired 64-col HMX weight.b:deep buffers + 4 bias banks + 4 scaled FP32 row_scale vectors.
 * Each row's 4-bit weights across n_kt blocks are rescaled into signed int8 [-127..+127]
 * relative to the per-row group max scale S_grp = max_{kt} |s_w[r, kt]| using 7-bit signed
 * block multipliers m = round(127 * s_w / S_grp) and rounded >>3 shift (0 shuffles needed!). */
__attribute__((noinline))
static void hvx_unpack_q4_block_to_hmx(
    const HVX_Vector * restrict raw_tiles,  /* n_kt * 20 HVX vectors (2560 B/tile) */
    uint8_t          * restrict wt_dst,     /* 2 * n_kt * 2048 B (pair0, pair1), 2048B-aligned */
    uint8_t          * restrict bias_dst,   /* 4 * 512 B, 256B-aligned */
    float            * restrict dscales_dst,/* 128 floats */
    uint32_t                    n_kt)
{
    const HVX_Vector v_absmask  = Q6_V_vsplat_R(0x7FFFFFFF);
    const HVX_Vector v_signmask = Q6_V_vsplat_R((int32_t)0x80000000u);
    const HVX_Vector v_eps      = vsplat_f32(1e-12f);
    const HVX_Vector v_127f     = vsplat_f32(127.0f);
    const HVX_Vector v_8_127f   = vsplat_f32(8.0f / 127.0f);
    const HVX_Vector v_0p5      = vsplat_f32(0.5f);
    const HVX_Vector v_127i     = Q6_V_vsplat_R(127);
    const HVX_Vector v_n127i    = Q6_V_vsplat_R(-127);
    const HVX_Vector v_0xff     = Q6_V_vsplat_R(0xFF);
    const HVX_Vector v0f        = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector v8         = Q6_Vb_vsplat_R(8);
    const HVX_Vector v4h        = Q6_Vh_vsplat_R(4);
    const HVX_Vector v_ones     = Q6_Vb_vsplat_R(1);
    const HVX_Vector vzero      = Q6_V_vzero();

    /* Pass 1: per-row group max absolute scale S_grp[sb] across n_kt blocks */
    HVX_Vector smax0 = vzero, smax1 = vzero, smax2 = vzero, smax3 = vzero;
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        const HVX_Vector *ws = raw_tiles + (size_t)kt * 20u + 16u;
        smax0 = Q6_Vw_vmax_VwVw(smax0, Q6_V_vand_VV(ws[0], v_absmask));
        smax1 = Q6_Vw_vmax_VwVw(smax1, Q6_V_vand_VV(ws[1], v_absmask));
        smax2 = Q6_Vw_vmax_VwVw(smax2, Q6_V_vand_VV(ws[2], v_absmask));
        smax3 = Q6_Vw_vmax_VwVw(smax3, Q6_V_vand_VV(ws[3], v_absmask));
    }

    HVX_Vector inv_s[4];
    HVX_Vector rsc[4];
    HVX_Vector smax[4] = { smax0, smax1, smax2, smax3 };
    for (uint32_t sb = 0; sb < 4u; sb++) {
        HVX_VectorPred nz = Q6_Q_vcmp_gt_VwVw(smax[sb], v_eps);
        HVX_Vector safe   = Q6_V_vmux_QVV(nz, smax[sb], v_eps);
        HVX_Vector inv    = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v_127f, hvx_rcp_pos_f32(safe)));
        inv_s[sb] = Q6_V_vmux_QVV(nz, inv, vzero);
        rsc[sb]   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(smax[sb], v_8_127f));
    }

    HVX_Vector sw[4] = { vzero, vzero, vzero, vzero };
    HVX_Vector l1[4] = { vzero, vzero, vzero, vzero };

    HVX_Vector *pair0 = (HVX_Vector *)wt_dst;
    HVX_Vector *pair1 = (HVX_Vector *)(wt_dst + (size_t)n_kt * HMX_TILE_SIZE);

    /* Pass 2: rescale 4-bit nibbles -> int8 HMX weight.b:deep tiles (zero shuffles!) */
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        const HVX_Vector *tv = raw_tiles + (size_t)kt * 20u;
        const HVX_Vector *ws = tv + 16u;
        HVX_Vector *dst_sb[4] = {
            pair0 + (size_t)kt * 16u + 0u,
            pair0 + (size_t)kt * 16u + 8u,
            pair1 + (size_t)kt * 16u + 0u,
            pair1 + (size_t)kt * 16u + 8u,
        };

        for (uint32_t sb = 0; sb < 4u; sb++) {
            HVX_Vector vf   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ws[sb], inv_s[sb]));
            HVX_Vector half = Q6_V_vor_VV(Q6_V_vand_VV(vf, v_signmask), v_0p5);
            HVX_Vector vr   = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vf, half));
            HVX_Vector vmw  = Q6_Vw_vmin_VwVw(v_127i, Q6_Vw_vmax_VwVw(v_n127i, Q6_Vw_equals_Vsf(vr)));
            HVX_Vector m1   = Q6_V_vand_VV(vmw, v_0xff);
            HVX_Vector m2   = Q6_V_vor_VV(m1, Q6_Vw_vasl_VwR(m1, 8));
            HVX_Vector m4   = Q6_V_vor_VV(m2, Q6_Vw_vasl_VwR(m2, 16));

            const HVX_Vector *tp = tv + sb * 4u;
            HVX_Vector *dp = dst_sb[sb];
            HVX_Vector sws = sw[sb];
            HVX_Vector l1s = l1[sb];

            #pragma clang loop unroll(full)
            for (uint32_t g = 0; g < 4u; g++) {
                HVX_Vector p    = tp[g];
                HVX_Vector q_lo = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(p, v0f), v8);
                HVX_Vector q_hi = Q6_Vb_vsub_VbVb(Q6_V_vand_VV(Q6_Vuh_vlsr_VuhR(p, 4), v0f), v8);

                HVX_VectorPair pr_lo = Q6_Wh_vmpy_VbVb(q_lo, m4);
                HVX_Vector w_lo = Q6_Vb_vshuffe_VbVb(
                    Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_hi_W(pr_lo), v4h), 3),
                    Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(pr_lo), v4h), 3));

                HVX_VectorPair pr_hi = Q6_Wh_vmpy_VbVb(q_hi, m4);
                HVX_Vector w_hi = Q6_Vb_vshuffe_VbVb(
                    Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_hi_W(pr_hi), v4h), 3),
                    Q6_Vh_vasr_VhR(Q6_Vh_vadd_VhVh(Q6_V_lo_W(pr_hi), v4h), 3));

                dp[2u * g + 0u] = w_lo;
                dp[2u * g + 1u] = w_hi;

                sws = Q6_Vw_vrmpyacc_VwVbVb(sws, w_lo, v_ones);
                sws = Q6_Vw_vrmpyacc_VwVbVb(sws, w_hi, v_ones);
                l1s = Q6_Vw_vrmpyacc_VwVubVb(l1s, Q6_Vb_vabs_Vb(w_lo), v_ones);
                l1s = Q6_Vw_vrmpyacc_VwVubVb(l1s, Q6_Vb_vabs_Vb(w_hi), v_ones);
            }
            sw[sb] = sws;
            l1[sb] = l1s;
        }
    }

    hmx_emit_bitnet_bias_32(rsc[0], sw[0], l1[0], dscales_dst + 0u,  (HVX_Vector *)(bias_dst + 0u * 512u));
    hmx_emit_bitnet_bias_32(rsc[1], sw[1], l1[1], dscales_dst + 32u, (HVX_Vector *)(bias_dst + 1u * 512u));
    hmx_emit_bitnet_bias_32(rsc[2], sw[2], l1[2], dscales_dst + 64u, (HVX_Vector *)(bias_dst + 2u * 512u));
    hmx_emit_bitnet_bias_32(rsc[3], sw[3], l1[3], dscales_dst + 96u, (HVX_Vector *)(bias_dst + 3u * 512u));
}

/* Pack 4 tokens (quad rg = 0..15) of FP32 activations into HMX W8A8 :cm uint8 tiles (ZP = 128) */
__attribute__((noinline))
static void hvx_pack_act_quad_hmx_u8(
    uint8_t     * restrict vtcm_act,
    const float * restrict x_base,
    size_t        x_stride_f32,
    uint32_t      k_start,
    uint32_t      n_kt,
    uint32_t      rg,
    uint32_t      M,
    const float * restrict inv_s)
{
    const uint32_t r0 = rg * 4u;
    if (r0 >= M) return;

    const HVX_Vector v_128p5 = Q6_V_vsplat_R(0x43008000);
    const HVX_Vector v_min   = Q6_Vh_vsplat_R(1);
    const HVX_Vector v_max   = Q6_Vh_vsplat_R(255);

    if (r0 + 3u < M) {
        const HVX_Vector *p0 = (const HVX_Vector *)(x_base + (size_t)(r0 + 0u) * x_stride_f32 + k_start);
        const HVX_Vector *p1 = (const HVX_Vector *)(x_base + (size_t)(r0 + 1u) * x_stride_f32 + k_start);
        const HVX_Vector *p2 = (const HVX_Vector *)(x_base + (size_t)(r0 + 2u) * x_stride_f32 + k_start);
        const HVX_Vector *p3 = (const HVX_Vector *)(x_base + (size_t)(r0 + 3u) * x_stride_f32 + k_start);
        const HVX_Vector v_inv0 = vsplat_f32(inv_s[r0 + 0u]);
        const HVX_Vector v_inv1 = vsplat_f32(inv_s[r0 + 1u]);
        const HVX_Vector v_inv2 = vsplat_f32(inv_s[r0 + 2u]);
        const HVX_Vector v_inv3 = vsplat_f32(inv_s[r0 + 3u]);

        for (uint32_t kt = 0; kt < n_kt; kt++) {
            HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0[kt], v_inv0), v_128p5)));
            HVX_Vector y1 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1[kt], v_inv1), v_128p5)));
            HVX_Vector y2 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p2[kt], v_inv2), v_128p5)));
            HVX_Vector y3 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p3[kt], v_inv3), v_128p5)));

            HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min), v_max);
            HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y3, y2), v_min), v_max);
            ((HVX_Vector *)(vtcm_act + (size_t)kt * HMX_TILE_SIZE))[rg] = Q6_Vb_vpacke_VhVh(vh23, vh01);
        }
        return;
    }

    /* Partial tail quad (1..3 valid rows): alias invalid pointers to valid p0, fill inactive lanes with 128 */
    const uint32_t valid = M - r0;
    const HVX_Vector *p0 = (const HVX_Vector *)(x_base + (size_t)(r0 + 0u) * x_stride_f32 + k_start);
    const HVX_Vector *p1 = (valid > 1u) ? (const HVX_Vector *)(x_base + (size_t)(r0 + 1u) * x_stride_f32 + k_start) : p0;
    const HVX_Vector *p2 = (valid > 2u) ? (const HVX_Vector *)(x_base + (size_t)(r0 + 2u) * x_stride_f32 + k_start) : p0;
    const HVX_Vector v_inv0 = vsplat_f32(inv_s[r0 + 0u]);
    const HVX_Vector v_inv1 = (valid > 1u) ? vsplat_f32(inv_s[r0 + 1u]) : Q6_V_vzero();
    const HVX_Vector v_inv2 = (valid > 2u) ? vsplat_f32(inv_s[r0 + 2u]) : Q6_V_vzero();
    const HVX_Vector v_128i = Q6_V_vsplat_R(128);

    for (uint32_t kt = 0; kt < n_kt; kt++) {
        HVX_Vector y0 = Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p0[kt], v_inv0), v_128p5)));
        HVX_Vector y1 = (valid > 1u)
            ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p1[kt], v_inv1), v_128p5)))
            : v_128i;
        HVX_Vector y2 = (valid > 2u)
            ? Q6_Vw_equals_Vsf(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_Vqf32Vsf(Q6_Vqf32_vmpy_VsfVsf(p2[kt], v_inv2), v_128p5)))
            : v_128i;

        HVX_Vector vh01 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(y1, y0), v_min), v_max);
        HVX_Vector vh23 = Q6_Vh_vmin_VhVh(Q6_Vh_vmax_VhVh(Q6_Vh_vpacke_VwVw(v_128i, y2), v_min), v_max);
        ((HVX_Vector *)(vtcm_act + (size_t)kt * HMX_TILE_SIZE))[rg] = Q6_Vb_vpacke_VhVh(vh23, vh01);
    }
}

/* Dequantize one 128-col block (4 x 64x32 HMX :cm hi/lo tiles) -> FP32 y_out (+ optional bias & residual) */
__attribute__((noinline))
static void hvx_hmx_epilogue_block_f32(
    const uint8_t * restrict out_base,    /* 4 * 4096 B (ct 0..3, each hi+lo 2048B) */
    const float   * restrict dscales,     /* 128 floats (row_scale * 2^p) */
    const float   * restrict act_scales,  /* M floats */
    const float   * restrict bias,        /* optional 128 floats (only on g == 0) */
    float         * restrict y_base,      /* y_out[p] + nb*128 */
    size_t          y_stride_f32,
    uint32_t        M,
    int             add_residual)
{
    const HVX_Vector sign_80 = Q6_Vb_vsplat_R(0x80);
    const uint32_t n_quads   = (M + 3u) >> 2;

    for (uint32_t ct = 0; ct < 4u; ct++) {
        const uint8_t *p_hi = out_base + (size_t)ct * (2u * HMX_TILE_SIZE);
        const HVX_Vector v_dw_qf = v_f32_to_qf32(*(const HVX_Vector *)(dscales + ct * 32u));
        const HVX_Vector v_bias  = bias ? *(const HVX_Vector *)(bias + ct * 32u) : Q6_V_vzero();
        float *yc = y_base + ct * 32u;

        for (uint32_t q = 0; q < n_quads; q++) {
            const uint8_t *pq = p_hi + (size_t)q * 128u;
            HVX_VectorPair i16 = Q6_W_vshuff_VVR(
                Q6_V_vxor_VV(*(const HVX_Vector *)pq, sign_80),
                *(const HVX_Vector *)(pq + HMX_TILE_SIZE), -1);
            HVX_VectorPair p01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(i16));
            HVX_VectorPair p23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(i16));

            const uint32_t r0 = q * 4u;
            HVX_Vector ints[4] = { Q6_V_lo_W(p01), Q6_V_hi_W(p01), Q6_V_lo_W(p23), Q6_V_hi_W(p23) };
            for (uint32_t j = 0; j < 4u && (r0 + j) < M; j++) {
                HVX_Vector vf = Q6_Vsf_equals_Vw(ints[j]);
                HVX_Vector va = vsplat_f32(act_scales[r0 + j]);
                HVX_Vector qv = Q6_Vqf32_vmpy_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(vf, va), v_dw_qf);
                if (bias) qv = Q6_Vqf32_vadd_Vqf32Vsf(qv, v_bias);
                HVX_Vector *yd = (HVX_Vector *)(yc + (size_t)(r0 + j) * y_stride_f32);
                if (add_residual) qv = Q6_Vqf32_vadd_Vqf32Vsf(qv, *yd);
                *yd = Q6_Vsf_equals_Vqf32(qv);
            }
        }
    }
}

typedef struct hmx_w8a8_batch_job {
    hexrt_llm_ctx_t *ctx;
    uint8_t         *vtcm_act;                   /* HMX_MAX_GRP_TILES * 2048 B, 2048B-aligned */
    uint8_t         *wt_buf[MAX_WORKERS];        /* 2 * HMX_MAX_GRP_TILES * 2048 B each, 2048B-aligned */
    uint8_t         *out_buf[MAX_WORKERS];       /* 4 * 4096 B each, 2048B-aligned */
    uint8_t         *bias_buf[MAX_WORKERS];      /* 4 * 512 B each, 256B-aligned */
    float           *dscales_buf[MAX_WORKERS];   /* 128 floats each */
    uint8_t         *raw_dma[MAX_WORKERS][2];    /* HMX_MAX_GRP_TILES * 1024 B each */
    const float     *x_in;
    size_t           x_stride_f32;
    const float     *norm_w;
    float           *x_norm_out;
    float            rms_norm_eps;
    uint32_t         M;                          /* 2..64 */
    uint32_t         n_projs;
    const uint8_t   *W[3];
    const float     *row_scales[3];
    const float     *bias[3];
    float           *y_out[3];
    size_t           y_stride_f32[3];
    uint32_t         n_blocks[3];
    uint32_t         K;
    float            inv_s[HMX_MAX_BATCH_M];
    float            act_scale[HMX_MAX_BATCH_M];
    int              add_residual;
    int              is_q4;
    phase_barrier_t  bar;
    uint64_t         prep_us;
} hmx_w8a8_batch_job_t;

static inline void hmx_map_global_block(
    uint32_t g_idx, uint32_t n_projs, const uint32_t *n_blocks, uint32_t *out_p, uint32_t *out_nb)
{
    uint32_t off = g_idx;
    for (uint32_t p = 0; p < n_projs; p++) {
        if (off < n_blocks[p]) { *out_p = p; *out_nb = off; return; }
        off -= n_blocks[p];
    }
    *out_p = 0; *out_nb = 0;
}

__attribute__((noinline))
static void hvx_hmx_w8a8_batch_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    hmx_w8a8_batch_job_t *j = (hmx_w8a8_batch_job_t *)arg;
    const uint32_t M  = j->M;
    const uint32_t K  = j->K;
    const uint32_t K4 = K / 4u;
    const uint32_t n_k_tiles = K / 32u;
    const uint32_t n_quads   = (M + 3u) >> 2;

    uint32_t total_blocks = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) total_blocks += j->n_blocks[p];
    if (total_blocks == 0) return;

    /* Split K into balanced K-groups (<=80 tiles for 2-bit, <=32 tiles for Q4_0) */
    const uint32_t max_grp_tiles = j->is_q4 ? Q4_HMX_GRP_TILES : HMX_MAX_GRP_TILES;
    const uint32_t n_groups = (n_k_tiles + max_grp_tiles - 1u) / max_grp_tiles;
    const uint32_t g_base   = n_k_tiles / n_groups;
    const uint32_t g_rem    = n_k_tiles % n_groups;

    /* 1. 4-thread parallel (optional RMSNorm) + global per-token AbsMax scale computation */
    uint64_t tp0 = (tid == 0) ? qtimer_us() : 0;
    const float *src_x   = j->norm_w ? j->x_norm_out : j->x_in;
    const size_t src_str = j->norm_w ? K : j->x_stride_f32;
    for (uint32_t m = tid; m < M; m += n_threads) {
        const float *xm = j->x_in + (size_t)m * j->x_stride_f32;
        float mx;
        if (j->norm_w) {
            mx = hvx_rmsnorm_f32(xm, j->norm_w, j->x_norm_out + (size_t)m * K, K, j->rms_norm_eps);
        } else {
            mx = hvx_absmax_f32(xm, K);
        }
        float gamma = (mx > 1e-5f) ? mx : 1e-5f;
        j->inv_s[m]     = 127.0f / gamma;
        j->act_scale[m] = gamma / 127.0f;
    }
    phase_barrier_wait(&j->bar, n_threads);
    if (tid == 0) j->prep_us = qtimer_us() - tp0;

    hexrt_llm_ctx_t *ctx = j->ctx;
    hex_dma_desc_1d_t *desc[2] = { ctx->dma_desc[tid][0], ctx->dma_desc[tid][1] };
    uint8_t *raw[2]            = { j->raw_dma[tid][0],    j->raw_dma[tid][1] };

    /* 2. Loop over K-groups */
    uint32_t kt0 = 0;
    for (uint32_t g = 0; g < n_groups; g++) {
        const uint32_t n_kt      = g_base + (g < g_rem ? 1u : 0u);
        const size_t   slice_off = j->is_q4 ? ((size_t)kt0 * Q4_TILE_BYTES)  : ((size_t)kt0 * 8u * VLEN);
        const size_t   slice_b   = j->is_q4 ? ((size_t)n_kt * Q4_TILE_BYTES) : ((size_t)n_kt * 8u * VLEN);
        const size_t   blk_bytes = j->is_q4 ? ((size_t)n_k_tiles * Q4_TILE_BYTES) : ((size_t)K4 * VLEN);

        /* Start Chunk-0 DDR->VTCM DMA BEFORE packing activations into vtcm_act! */
        if (tid < total_blocks) {
            uint32_t p0, nb0;
            hmx_map_global_block(tid, j->n_projs, j->n_blocks, &p0, &nb0);
            hex_dmstart(desc[0], raw[0],
                        j->W[p0] + (size_t)nb0 * blk_bytes + slice_off,
                        (uint32_t)slice_b);
        }

        /* 4-thread HVX pack M tokens into HMX vtcm_act (:cm, ZP=128) */
        for (uint32_t rg = tid; rg < n_quads; rg += n_threads) {
            hvx_pack_act_quad_hmx_u8(j->vtcm_act, src_x, src_str, kt0 * 32u, n_kt, rg, M, j->inv_s);
        }

        uint32_t slot = 0;
        for (uint32_t g0 = 0; g0 < total_blocks; g0 += n_threads) {
            const uint32_t C = (total_blocks - g0 < n_threads) ? (total_blocks - g0) : n_threads;
            const int has_blk = (tid < C);
            uint32_t my_p = 0, my_nb = 0;

            if (has_blk) {
                hmx_map_global_block(g0 + tid, j->n_projs, j->n_blocks, &my_p, &my_nb);
                hex_dmwait();

                /* Prefetch NEXT chunk's weight slice into raw[slot^1] while HVX unpacks + HMX runs! */
                uint32_t next_g = g0 + n_threads + tid;
                if (next_g < total_blocks) {
                    uint32_t np, nnb;
                    hmx_map_global_block(next_g, j->n_projs, j->n_blocks, &np, &nnb);
                    hex_dmstart(desc[slot ^ 1], raw[slot ^ 1],
                                j->W[np] + (size_t)nnb * blk_bytes + slice_off,
                                (uint32_t)slice_b);
                }

                /* Unpack 128-row weight slice -> paired 64-col HMX int8 tiles + bias + dscales */
                if (j->is_q4) {
                    hvx_unpack_q4_block_to_hmx(
                        (const HVX_Vector *)raw[slot],
                        j->wt_buf[tid],
                        j->bias_buf[tid],
                        j->dscales_buf[tid],
                        n_kt);
                } else {
                    hvx_unpack_2bit_block_to_hmx(
                        (const HVX_Vector *)raw[slot],
                        j->wt_buf[tid],
                        j->bias_buf[tid],
                        j->dscales_buf[tid],
                        j->row_scales[my_p] + (size_t)my_nb * VLEN,
                        n_kt);
                }
            }

            /* Barrier 1: all HVX threads finished vtcm_act (chunk 0) & wt_buf unpack */
            phase_barrier_wait(&j->bar, n_threads);

            /* Thread 0 executes HMX 64x64 W8A8 matmul on all C blocks (2*C pairs = up to 512 cols!) */
            if (tid == 0) {
                asm volatile("syncht\n" ::: "memory");
                for (uint32_t b = 0; b < C; b++) {
                    const uint8_t *wt_b   = j->wt_buf[b];
                    const uint8_t *bias_b = j->bias_buf[b];
                    uint8_t       *out_b  = j->out_buf[b];
                    for (uint32_t pr = 0; pr < 2u; pr++) {
                        const uint8_t *wt_p = wt_b   + (size_t)pr * n_kt * HMX_TILE_SIZE;
                        const uint8_t *bp0  = bias_b + (size_t)(2u * pr + 0u) * 512u;
                        const uint8_t *bp1  = bias_b + (size_t)(2u * pr + 1u) * 512u;
                        uint8_t       *op0  = out_b  + (size_t)(2u * pr + 0u) * (2u * HMX_TILE_SIZE);
                        uint8_t       *op1  = out_b  + (size_t)(2u * pr + 1u) * (2u * HMX_TILE_SIZE);
                        hmx_v73_mpy_64c_pair(
                            j->vtcm_act, wt_p, n_kt,
                            bp0, bp0 + HMX_BIAS_BANK_SIZE,
                            bp1, bp1 + HMX_BIAS_BANK_SIZE,
                            op0, op0 + HMX_TILE_SIZE,
                            op1, op1 + HMX_TILE_SIZE);
                    }
                }
                asm volatile("syncht\n" ::: "memory");
            }

            /* Barrier 2: HMX outputs drained to VTCM */
            phase_barrier_wait(&j->bar, n_threads);

            /* 4-thread HVX epilogue: each thread writes its own 128-row output slice */
            if (has_blk) {
                const float *my_bias = (g == 0 && j->bias[my_p]) ? (j->bias[my_p] + (size_t)my_nb * VLEN) : NULL;
                int add_res = (g > 0) ? 1 : j->add_residual;
                hvx_hmx_epilogue_block_f32(
                    j->out_buf[tid],
                    j->dscales_buf[tid],
                    j->act_scale,
                    my_bias,
                    j->y_out[my_p] + (size_t)my_nb * VLEN,
                    j->y_stride_f32[my_p],
                    M, add_res);
            }

            slot ^= 1u;
        }
        kt0 += n_kt;
    }
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 4: RoPE (NeoX half-split & Normal interleaved)
 * ============================================================================ */

static void hvx_rope_heads_f32(
    float       * restrict x,
    const float * restrict cos_sin_pos,
    uint32_t n_heads,
    uint32_t head_dim,
    int      rope_neox)
{
    const uint32_t half = head_dim / 2u;
    const float *cos_p  = cos_sin_pos;
    const float *sin_p  = cos_sin_pos + half;

    if (rope_neox) {
        /* NeoX style: pair (h[j], h[j + half]) for j in [0..half-1].
         * For head_dim=128 -> half=64 = 2 HVX FP32 vectors! */
        const uint32_t hv = half / VLEN_F32;
        const HVX_Vector *vc = (const HVX_Vector *)cos_p;
        const HVX_Vector *vs = (const HVX_Vector *)sin_p;

        for (uint32_t h = 0; h < n_heads; h++) {
            HVX_Vector *v0 = (HVX_Vector *)(x + (size_t)h * head_dim);
            HVX_Vector *v1 = (HVX_Vector *)(x + (size_t)h * head_dim + half);
            for (uint32_t i = 0; i < hv; i++) {
                HVX_Vector x0 = v0[i];
                HVX_Vector x1 = v1[i];
                HVX_Vector c  = vc[i];
                HVX_Vector s  = vs[i];
                HVX_Vector y0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, c), Q6_Vqf32_vmpy_VsfVsf(x1, s)));
                HVX_Vector y1 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, c), Q6_Vqf32_vmpy_VsfVsf(x0, s)));
                v0[i] = y0;
                v1[i] = y1;
            }
        }
    } else {
        /* Normal Llama GGUF style: interleaved pairs (h[2j], h[2j+1]) */
        const uint32_t hv = half / VLEN_F32;
        const HVX_Vector *vc = (const HVX_Vector *)cos_p;
        const HVX_Vector *vs = (const HVX_Vector *)sin_p;

        for (uint32_t h = 0; h < n_heads; h++) {
            HVX_Vector *vh = (HVX_Vector *)(x + (size_t)h * head_dim);
            for (uint32_t i = 0; i < hv; i++) {
                /* vdeal(-4) splits 64 interleaved floats in (vh[2i], vh[2i+1]) into lo=evens, hi=odds */
                HVX_VectorPair dp = Q6_W_vdeal_VVR(vh[2 * i + 1], vh[2 * i + 0], -4);
                HVX_Vector x0 = Q6_V_lo_W(dp);
                HVX_Vector x1 = Q6_V_hi_W(dp);
                HVX_Vector c  = vc[i];
                HVX_Vector s  = vs[i];
                HVX_Vector y0 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vsub_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x0, c), Q6_Vqf32_vmpy_VsfVsf(x1, s)));
                HVX_Vector y1 = Q6_Vsf_equals_Vqf32(
                    Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(x1, c), Q6_Vqf32_vmpy_VsfVsf(x0, s)));
                HVX_VectorPair sp = Q6_W_vshuff_VVR(y1, y0, -4);
                vh[2 * i + 0] = Q6_V_lo_W(sp);
                vh[2 * i + 1] = Q6_V_hi_W(sp);
            }
        }
    }
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 5: Shuffled FP16 KV Cache Store + 4-Thread GQA Attention
 * ============================================================================ */

/* Pack 2 FP32 vectors (64 floats) -> 1 shuffled FP16 HVX vector (zero vdeal needed!) */
static inline HVX_Vector hvx_pack_f32_to_f16_shuff(HVX_Vector v0, HVX_Vector v1) {
    const HVX_Vector vmax = vsplat_f32(65504.0f);
    const HVX_Vector vmin = vsplat_f32(-65504.0f);
    v0 = Q6_Vsf_vmax_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(vmax, v0));
    v1 = Q6_Vsf_vmax_VsfVsf(vmin, Q6_Vsf_vmin_VsfVsf(vmax, v1));
    HVX_Vector q0 = v_f32_to_qf32(v0);
    HVX_Vector q1 = v_f32_to_qf32(v1);
    return Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
}

/* Contiguous per-KV-head layout: [n_kv_heads, max_seq, head_dim] shuffled FP16 */
static void hvx_store_kv_f16(
    const float * restrict k_f32,
    const float * restrict v_f32,
    uint16_t    * restrict k_cache,
    uint16_t    * restrict v_cache,
    uint32_t pos,
    uint32_t max_seq,
    uint32_t n_kv_heads,
    uint32_t head_dim)
{
    const uint32_t n_f16v = head_dim / VLEN_F16;
    const size_t head_stride_u16 = (size_t)max_seq * head_dim;

    for (uint32_t kv_h = 0; kv_h < n_kv_heads; kv_h++) {
        const HVX_Vector *vk = (const HVX_Vector *)(k_f32 + (size_t)kv_h * head_dim);
        const HVX_Vector *vv = (const HVX_Vector *)(v_f32 + (size_t)kv_h * head_dim);
        const size_t off_u16 = (size_t)kv_h * head_stride_u16 + (size_t)pos * head_dim;
        HVX_Vector *kd = (HVX_Vector *)(k_cache + off_u16);
        HVX_Vector *vd = (HVX_Vector *)(v_cache + off_u16);
        for (uint32_t i = 0; i < n_f16v; i++) {
            kd[i] = hvx_pack_f32_to_f16_shuff(vk[2 * i + 0], vk[2 * i + 1]);
            vd[i] = hvx_pack_f32_to_f16_shuff(vv[2 * i + 0], vv[2 * i + 1]);
        }
    }
    asm volatile(" syncht\n" : : : "memory");
}

typedef struct gqa_attn_job {
    hexrt_llm_ctx_t *ctx;
    const float     *q;
    const uint16_t  *k_cache;
    const uint16_t  *v_cache;
    float           *attn_out;
    float           *scores_base;  /* [MAX_WORKERS * 4 * max_seq] in L1D/L2-cached heap */
    uint16_t        *probs16_base; /* [MAX_WORKERS * 4 * max_seq] in L1D/L2-cached heap */
    uint32_t         n_heads;
    uint32_t         n_kv_heads;
    uint32_t         head_dim;
    uint32_t         seq_len;     /* pos + 1 */
    uint32_t         max_seq;
    float            scale;       /* 1 / sqrt(head_dim) */
} gqa_attn_job_t;

/* 2-to-1 qf32 butterfly fold: lo half gets adjacent-pair sums of `a`, hi half gets adjacent-pair sums of `b`.
 * Applying 5 times across 32 tokens yields exact linear `[sum(t0), ..., sum(t31)]` with ZERO vextract! */
static inline HVX_Vector hvx_fold2_qf32(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair d = Q6_W_vdeal_VVR(b, a, -4);
    return Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(d), Q6_V_hi_W(d));
}

static inline uint16_t fast_pos_f32_to_f16(float f) {
    uint32_t u = f32_to_u32(f) + 0x1000u; /* round-to-nearest */
    uint32_t exp = (u >> 23) & 0xFFu;
    if (exp < 113u) return 0u; /* < 2^-14 (~6.1e-5) */
    if (exp > 142u) return 0x7BFFu;
    return (uint16_t)(((exp - 112u) << 10) | ((u >> 13) & 0x3FFu));
}

/* Numerically stable HVX Softmax outputting linear FP16 probabilities directly for fast Vhf*Vhf V-loop! */
static inline void hvx_softmax_to_f16(float *scores, uint16_t *probs16, uint32_t seq_len, float max_s) {
    const uint32_t nvec_s = seq_len / VLEN_F32;
    const HVX_Vector v_maxs = vsplat_f32(max_s);
    HVX_Vector *vsc = (HVX_Vector *)scores;
    HVX_Vector v_sum = Q6_V_vzero();
    for (uint32_t v = 0; v < nvec_s; v++) {
        HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vsc[v], v_maxs));
        HVX_Vector e    = hvx_exp_f32(diff);
        vsc[v] = e;
        v_sum = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, v_f32_to_qf32(e));
    }
    float sum_p = (nvec_s > 0) ? hvx_hsum_qf32(v_sum) : 0.0f;
    for (uint32_t t = nvec_s * VLEN_F32; t < seq_len; t++) {
        float e = fast_expf(scores[t] - max_s);
        scores[t] = e;
        sum_p += e;
    }
    float inv_sum = 1.0f / sum_p;
    HVX_Vector v_invs = vsplat_f32(inv_sum);

    /* Normalize & pack 64 tokens per HVX store directly into linear FP16 via Q6_Vh_vdeal_Vh! */
    const uint32_t n_pairs = nvec_s / 2u;
    HVX_Vector *vp16 = (HVX_Vector *)probs16;
    for (uint32_t k = 0; k < n_pairs; k++) {
        HVX_Vector q0 = Q6_Vqf32_vmpy_VsfVsf(vsc[2 * k + 0], v_invs);
        HVX_Vector q1 = Q6_Vqf32_vmpy_VsfVsf(vsc[2 * k + 1], v_invs);
        HVX_Vector h_shuff = Q6_Vhf_equals_Wqf32(Q6_W_vcombine_VV(q1, q0));
        vp16[k] = Q6_Vh_vdeal_Vh(h_shuff);
    }
    for (uint32_t t = n_pairs * 64u; t < seq_len; t++) {
        probs16[t] = fast_pos_f32_to_f16(scores[t] * inv_sum);
    }
}

/* Helper: fold 8 consecutive K tokens into 1 qf32 vector per Q head (0 stack spills!) */
static inline void hvx_qk_dot8_4q_hd128(
    const HVX_Vector * restrict kb,
    HVX_Vector q0_0, HVX_Vector q0_1,
    HVX_Vector q1_0, HVX_Vector q1_1,
    HVX_Vector q2_0, HVX_Vector q2_1,
    HVX_Vector q3_0, HVX_Vector q3_1,
    HVX_Vector *out0, HVX_Vector *out1, HVX_Vector *out2, HVX_Vector *out3)
{
    HVX_Vector f4_0, f4_1, f4_2, f4_3;
    for (uint32_t half = 0; half < 2u; half++) {
        const HVX_Vector *kh = kb + (size_t)half * 8u;
        HVX_Vector k00 = kh[0], k01 = kh[1], k10 = kh[2], k11 = kh[3];
        #define DOT2_PAIR(qa, qb, dst) do { \
            HVX_VectorPair pa0 = Q6_Wqf32_vmpy_VhfVhf((qa), k00), pb0 = Q6_Wqf32_vmpy_VhfVhf((qb), k01); \
            HVX_Vector r0 = Q6_Vqf32_vadd_Vqf32Vqf32( \
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pa0), Q6_V_hi_W(pa0)), \
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pb0), Q6_V_hi_W(pb0))); \
            HVX_VectorPair pa1 = Q6_Wqf32_vmpy_VhfVhf((qa), k10), pb1 = Q6_Wqf32_vmpy_VhfVhf((qb), k11); \
            HVX_Vector r1 = Q6_Vqf32_vadd_Vqf32Vqf32( \
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pa1), Q6_V_hi_W(pa1)), \
                Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(pb1), Q6_V_hi_W(pb1))); \
            (dst) = hvx_fold2_qf32(r0, r1); \
        } while (0)

        HVX_Vector p0, p1, p2, p3;
        DOT2_PAIR(q0_0, q0_1, p0);
        DOT2_PAIR(q1_0, q1_1, p1);
        DOT2_PAIR(q2_0, q2_1, p2);
        DOT2_PAIR(q3_0, q3_1, p3);

        k00 = kh[4]; k01 = kh[5]; k10 = kh[6]; k11 = kh[7];
        HVX_Vector q0, q1, q2, q3;
        DOT2_PAIR(q0_0, q0_1, q0);
        DOT2_PAIR(q1_0, q1_1, q1);
        DOT2_PAIR(q2_0, q2_1, q2);
        DOT2_PAIR(q3_0, q3_1, q3);
        #undef DOT2_PAIR

        if (half == 0u) {
            f4_0 = hvx_fold2_qf32(p0, q0);
            f4_1 = hvx_fold2_qf32(p1, q1);
            f4_2 = hvx_fold2_qf32(p2, q2);
            f4_3 = hvx_fold2_qf32(p3, q3);
        } else {
            *out0 = hvx_fold2_qf32(f4_0, hvx_fold2_qf32(p0, q0));
            *out1 = hvx_fold2_qf32(f4_1, hvx_fold2_qf32(p1, q1));
            *out2 = hvx_fold2_qf32(f4_2, hvx_fold2_qf32(p2, q2));
            *out3 = hvx_fold2_qf32(f4_3, hvx_fold2_qf32(p3, q3));
        }
    }
}

/* Fast 4-Q-head batched GQA path for head_dim=128:
 *   - 32-token vdeal(-4) butterfly QK reduction (ZERO vextract, ZERO h4[4][8] stack spills!)
 *   - FP16 probability Q6_Wqf32_vmpy_VhfVhf V-accumulation (ZERO one_hf unpack, 2x fewer ops!)
 *   - Contiguous per-KV-head L2-prefetched streaming */
__attribute__((noinline))
static void hvx_gqa_attn_4q_hd128(
    const gqa_attn_job_t *j,
    uint32_t              tid,
    uint32_t              kv_h,
    uint32_t              h_base,
    float                *scores_4,
    uint16_t             *probs16_4,
    HVX_Vector            v_scale)
{
    const uint32_t seq_len  = j->seq_len;
    const uint32_t s_stride = (j->max_seq + 63u) & ~63u;
    const size_t   kv_off   = (size_t)kv_h * j->max_seq * 128u;
    const size_t   kv_bytes = (size_t)seq_len * 256u;
    const HVX_Vector *k_base = (const HVX_Vector *)(j->k_cache + kv_off);
    const HVX_Vector *v_base = (const HVX_Vector *)(j->v_cache + kv_off);
    (void)tid;
    hex_l2fetch_bytes(k_base, kv_bytes);

    float    *sc0 = scores_4  + (size_t)0 * s_stride;
    float    *sc1 = scores_4  + (size_t)1 * s_stride;
    float    *sc2 = scores_4  + (size_t)2 * s_stride;
    float    *sc3 = scores_4  + (size_t)3 * s_stride;
    uint16_t *pf0 = probs16_4 + (size_t)0 * s_stride;
    uint16_t *pf1 = probs16_4 + (size_t)1 * s_stride;
    uint16_t *pf2 = probs16_4 + (size_t)2 * s_stride;
    uint16_t *pf3 = probs16_4 + (size_t)3 * s_stride;

    /* Pre-scale all 4 Q heads and pack into shuffled FP16 registers (8 vectors total) */
    HVX_Vector q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1;
    {
        const HVX_Vector *vq0 = (const HVX_Vector *)(j->q + (size_t)(h_base + 0) * 128u);
        const HVX_Vector *vq1 = (const HVX_Vector *)(j->q + (size_t)(h_base + 1) * 128u);
        const HVX_Vector *vq2 = (const HVX_Vector *)(j->q + (size_t)(h_base + 2) * 128u);
        const HVX_Vector *vq3 = (const HVX_Vector *)(j->q + (size_t)(h_base + 3) * 128u);
        q0_0 = hvx_pack_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0[0], v_scale)),
                                         Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0[1], v_scale)));
        q0_1 = hvx_pack_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0[2], v_scale)),
                                         Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq0[3], v_scale)));
        q1_0 = hvx_pack_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1[0], v_scale)),
                                         Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1[1], v_scale)));
        q1_1 = hvx_pack_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1[2], v_scale)),
                                         Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq1[3], v_scale)));
        q2_0 = hvx_pack_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq2[0], v_scale)),
                                         Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq2[1], v_scale)));
        q2_1 = hvx_pack_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq2[2], v_scale)),
                                         Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq2[3], v_scale)));
        q3_0 = hvx_pack_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq3[0], v_scale)),
                                         Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq3[1], v_scale)));
        q3_1 = hvx_pack_f32_to_f16_shuff(Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq3[2], v_scale)),
                                         Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq3[3], v_scale)));
    }

    /* 1. Single contiguous pass over K using on-the-fly 32-token vdeal(-4) butterfly tree */
    HVX_Vector vm0 = vsplat_f32(-1e30f), vm1 = vm0, vm2 = vm0, vm3 = vm0;
    uint32_t t = 0;

    for (; t + 31u < seq_len; t += 32u) {
        HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3;
        HVX_Vector c0, c1, c2, c3, d0, d1, d2, d3;
        hvx_qk_dot8_4q_hd128(k_base + (size_t)(t +  0u) * 2u, q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1, &a0, &a1, &a2, &a3);
        hvx_qk_dot8_4q_hd128(k_base + (size_t)(t +  8u) * 2u, q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1, &b0, &b1, &b2, &b3);
        HVX_Vector h0 = hvx_fold2_qf32(a0, b0);
        HVX_Vector h1 = hvx_fold2_qf32(a1, b1);
        HVX_Vector h2 = hvx_fold2_qf32(a2, b2);
        HVX_Vector h3 = hvx_fold2_qf32(a3, b3);
        hvx_qk_dot8_4q_hd128(k_base + (size_t)(t + 16u) * 2u, q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1, &c0, &c1, &c2, &c3);
        hvx_qk_dot8_4q_hd128(k_base + (size_t)(t + 24u) * 2u, q0_0, q0_1, q1_0, q1_1, q2_0, q2_1, q3_0, q3_1, &d0, &d1, &d2, &d3);

        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(hvx_fold2_qf32(h0, hvx_fold2_qf32(c0, d0)));
        HVX_Vector s1 = Q6_Vsf_equals_Vqf32(hvx_fold2_qf32(h1, hvx_fold2_qf32(c1, d1)));
        HVX_Vector s2 = Q6_Vsf_equals_Vqf32(hvx_fold2_qf32(h2, hvx_fold2_qf32(c2, d2)));
        HVX_Vector s3 = Q6_Vsf_equals_Vqf32(hvx_fold2_qf32(h3, hvx_fold2_qf32(c3, d3)));
        *(HVX_Vector *)(sc0 + t) = s0; vm0 = Q6_Vsf_vmax_VsfVsf(vm0, s0);
        *(HVX_Vector *)(sc1 + t) = s1; vm1 = Q6_Vsf_vmax_VsfVsf(vm1, s1);
        *(HVX_Vector *)(sc2 + t) = s2; vm2 = Q6_Vsf_vmax_VsfVsf(vm2, s2);
        *(HVX_Vector *)(sc3 + t) = s3; vm3 = Q6_Vsf_vmax_VsfVsf(vm3, s3);
    }

    float m0 = hvx_hmax_f32(vm0);
    float m1 = hvx_hmax_f32(vm1);
    float m2 = hvx_hmax_f32(vm2);
    float m3 = hvx_hmax_f32(vm3);

    for (; t < seq_len; t++) {
        HVX_Vector k0 = k_base[2 * t + 0];
        HVX_Vector k1 = k_base[2 * t + 1];
        HVX_VectorPair p0a = Q6_Wqf32_vmpy_VhfVhf(q0_0, k0), p0b = Q6_Wqf32_vmpy_VhfVhf(q0_1, k1);
        HVX_VectorPair p1a = Q6_Wqf32_vmpy_VhfVhf(q1_0, k0), p1b = Q6_Wqf32_vmpy_VhfVhf(q1_1, k1);
        HVX_VectorPair p2a = Q6_Wqf32_vmpy_VhfVhf(q2_0, k0), p2b = Q6_Wqf32_vmpy_VhfVhf(q2_1, k1);
        HVX_VectorPair p3a = Q6_Wqf32_vmpy_VhfVhf(q3_0, k0), p3b = Q6_Wqf32_vmpy_VhfVhf(q3_1, k1);
        float s0 = hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0a), Q6_V_hi_W(p0a)),
                                                         Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0b), Q6_V_hi_W(p0b))));
        float s1 = hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1a), Q6_V_hi_W(p1a)),
                                                         Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1b), Q6_V_hi_W(p1b))));
        float s2 = hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2a), Q6_V_hi_W(p2a)),
                                                         Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2b), Q6_V_hi_W(p2b))));
        float s3 = hvx_hsum_qf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p3a), Q6_V_hi_W(p3a)),
                                                         Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p3b), Q6_V_hi_W(p3b))));
        sc0[t] = s0; if (s0 > m0) m0 = s0;
        sc1[t] = s1; if (s1 > m1) m1 = s1;
        sc2[t] = s2; if (s2 > m2) m2 = s2;
        sc3[t] = s3; if (s3 > m3) m3 = s3;
    }

    /* Prefetch V BEFORE running 4x Softmax so V streams into L2 while exp() runs! */
    hex_l2fetch_bytes(v_base, kv_bytes);

    /* 2. Softmax -> packed linear FP16 probabilities for all 4 Q heads */
    hvx_softmax_to_f16(sc0, pf0, seq_len, m0);
    hvx_softmax_to_f16(sc1, pf1, seq_len, m1);
    hvx_softmax_to_f16(sc2, pf2, seq_len, m2);
    hvx_softmax_to_f16(sc3, pf3, seq_len, m3);

    /* 3. Direct Vhf * Vhf -> Wqf32 branchless V-accumulation (ZERO one_hf unpack, 2x fewer ops!) */
    const HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector a00 = vzero, a01 = vzero, a02 = vzero, a03 = vzero;
    HVX_Vector a10 = vzero, a11 = vzero, a12 = vzero, a13 = vzero;
    HVX_Vector a20 = vzero, a21 = vzero, a22 = vzero, a23 = vzero;
    HVX_Vector a30 = vzero, a31 = vzero, a32 = vzero, a33 = vzero;

    for (uint32_t ti = 0; ti < seq_len; ti++) {
        HVX_Vector v0 = v_base[2 * ti + 0];
        HVX_Vector v1 = v_base[2 * ti + 1];

        HVX_Vector vp0 = Q6_Vh_vsplat_R((int32_t)pf0[ti]);
        HVX_VectorPair m0a = Q6_Wqf32_vmpy_VhfVhf(v0, vp0);
        HVX_VectorPair m0b = Q6_Wqf32_vmpy_VhfVhf(v1, vp0);
        a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_V_lo_W(m0a));
        a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_V_hi_W(m0a));
        a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_V_lo_W(m0b));
        a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_V_hi_W(m0b));

        HVX_Vector vp1 = Q6_Vh_vsplat_R((int32_t)pf1[ti]);
        HVX_VectorPair m1a = Q6_Wqf32_vmpy_VhfVhf(v0, vp1);
        HVX_VectorPair m1b = Q6_Wqf32_vmpy_VhfVhf(v1, vp1);
        a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_V_lo_W(m1a));
        a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_V_hi_W(m1a));
        a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_V_lo_W(m1b));
        a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_V_hi_W(m1b));

        HVX_Vector vp2 = Q6_Vh_vsplat_R((int32_t)pf2[ti]);
        HVX_VectorPair m2a = Q6_Wqf32_vmpy_VhfVhf(v0, vp2);
        HVX_VectorPair m2b = Q6_Wqf32_vmpy_VhfVhf(v1, vp2);
        a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_V_lo_W(m2a));
        a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_V_hi_W(m2a));
        a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_V_lo_W(m2b));
        a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_V_hi_W(m2b));

        HVX_Vector vp3 = Q6_Vh_vsplat_R((int32_t)pf3[ti]);
        HVX_VectorPair m3a = Q6_Wqf32_vmpy_VhfVhf(v0, vp3);
        HVX_VectorPair m3b = Q6_Wqf32_vmpy_VhfVhf(v1, vp3);
        a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_V_lo_W(m3a));
        a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_V_hi_W(m3a));
        a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_V_lo_W(m3b));
        a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_V_hi_W(m3b));
    }

    HVX_Vector *vo0 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 0) * 128u);
    HVX_Vector *vo1 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 1) * 128u);
    HVX_Vector *vo2 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 2) * 128u);
    HVX_Vector *vo3 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 3) * 128u);
    vo0[0] = Q6_Vsf_equals_Vqf32(a00); vo0[1] = Q6_Vsf_equals_Vqf32(a01);
    vo0[2] = Q6_Vsf_equals_Vqf32(a02); vo0[3] = Q6_Vsf_equals_Vqf32(a03);
    vo1[0] = Q6_Vsf_equals_Vqf32(a10); vo1[1] = Q6_Vsf_equals_Vqf32(a11);
    vo1[2] = Q6_Vsf_equals_Vqf32(a12); vo1[3] = Q6_Vsf_equals_Vqf32(a13);
    vo2[0] = Q6_Vsf_equals_Vqf32(a20); vo2[1] = Q6_Vsf_equals_Vqf32(a21);
    vo2[2] = Q6_Vsf_equals_Vqf32(a22); vo2[3] = Q6_Vsf_equals_Vqf32(a23);
    vo3[0] = Q6_Vsf_equals_Vqf32(a30); vo3[1] = Q6_Vsf_equals_Vqf32(a31);
    vo3[2] = Q6_Vsf_equals_Vqf32(a32); vo3[3] = Q6_Vsf_equals_Vqf32(a33);
}

__attribute__((noinline))
static void hvx_gqa_attn_single_q(
    const gqa_attn_job_t *j,
    uint32_t              tid,
    uint32_t              h,
    uint32_t              kv_h,
    float                *scores,
    uint16_t             *probs16,
    HVX_Vector            v_scale)
{
    const uint32_t hd       = j->head_dim;
    const uint32_t n_f16v   = hd / VLEN_F16;
    const uint32_t seq_len  = j->seq_len;
    const size_t   kv_off   = (size_t)kv_h * j->max_seq * hd;
    const size_t   kv_bytes = (size_t)seq_len * hd * 2u;
    const HVX_Vector *k_base = (const HVX_Vector *)(j->k_cache + kv_off);
    const HVX_Vector *v_base = (const HVX_Vector *)(j->v_cache + kv_off);
    (void)tid;
    hex_l2fetch_bytes(k_base, kv_bytes);

    const HVX_Vector *vq = (const HVX_Vector *)(j->q + (size_t)h * hd);
    HVX_Vector q_hf[4];
    for (uint32_t c = 0; c < n_f16v; c++) {
        HVX_Vector q0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq[2 * c + 0], v_scale));
        HVX_Vector q1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq[2 * c + 1], v_scale));
        q_hf[c] = hvx_pack_f32_to_f16_shuff(q0, q1);
    }

    HVX_Vector v_maxs = vsplat_f32(-1e30f);
    HVX_Vector h4[8];
    uint32_t t = 0;
    for (; t + 31u < seq_len; t += 32u) {
        for (uint32_t s = 0; s < 8u; s++) {
            const HVX_Vector *kh0 = k_base + (size_t)(t + 4u * s + 0u) * n_f16v;
            const HVX_Vector *kh1 = k_base + (size_t)(t + 4u * s + 1u) * n_f16v;
            const HVX_Vector *kh2 = k_base + (size_t)(t + 4u * s + 2u) * n_f16v;
            const HVX_Vector *kh3 = k_base + (size_t)(t + 4u * s + 3u) * n_f16v;
            HVX_Vector r0 = Q6_V_vzero(), r1 = Q6_V_vzero(), r2 = Q6_V_vzero(), r3 = Q6_V_vzero();
            for (uint32_t c = 0; c < n_f16v; c++) {
                HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh0[c]);
                HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh1[c]);
                HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh2[c]);
                HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh3[c]);
                r0 = Q6_Vqf32_vadd_Vqf32Vqf32(r0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0)));
                r1 = Q6_Vqf32_vadd_Vqf32Vqf32(r1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1)));
                r2 = Q6_Vqf32_vadd_Vqf32Vqf32(r2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2)));
                r3 = Q6_Vqf32_vadd_Vqf32Vqf32(r3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p3), Q6_V_hi_W(p3)));
            }
            h4[s] = hvx_fold2_qf32(hvx_fold2_qf32(r0, r1), hvx_fold2_qf32(r2, r3));
        }
        HVX_Vector a0 = hvx_fold2_qf32(h4[0], h4[1]);
        HVX_Vector a1 = hvx_fold2_qf32(h4[2], h4[3]);
        HVX_Vector a2 = hvx_fold2_qf32(h4[4], h4[5]);
        HVX_Vector a3 = hvx_fold2_qf32(h4[6], h4[7]);
        HVX_Vector s32 = Q6_Vsf_equals_Vqf32(hvx_fold2_qf32(hvx_fold2_qf32(a0, a1), hvx_fold2_qf32(a2, a3)));
        *(HVX_Vector *)(scores + t) = s32;
        v_maxs = Q6_Vsf_vmax_VsfVsf(v_maxs, s32);
    }

    float max_s = hvx_hmax_f32(v_maxs);
    for (; t < seq_len; t++) {
        const HVX_Vector *kh = k_base + (size_t)t * n_f16v;
        HVX_Vector sum_qf = Q6_V_vzero();
        for (uint32_t c = 0; c < n_f16v; c++) {
            HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh[c]);
            sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_V_lo_W(p));
            sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_V_hi_W(p));
        }
        float s = hvx_hsum_qf32(sum_qf);
        scores[t] = s;
        if (s > max_s) max_s = s;
    }

    hex_l2fetch_bytes(v_base, kv_bytes);
    hvx_softmax_to_f16(scores, probs16, seq_len, max_s);

    HVX_Vector acc_lo[4], acc_hi[4];
    for (uint32_t c = 0; c < n_f16v; c++) {
        acc_lo[c] = Q6_V_vzero();
        acc_hi[c] = Q6_V_vzero();
    }
    for (uint32_t ti = 0; ti < seq_len; ti++) {
        uint16_t p16 = probs16[ti];
        if (p16 == 0u) continue;
        const HVX_Vector *vh = v_base + (size_t)ti * n_f16v;
        HVX_Vector vp = Q6_Vh_vsplat_R((int32_t)p16);
        for (uint32_t c = 0; c < n_f16v; c++) {
            HVX_VectorPair vf = Q6_Wqf32_vmpy_VhfVhf(vh[c], vp);
            acc_lo[c] = Q6_Vqf32_vadd_Vqf32Vqf32(acc_lo[c], Q6_V_lo_W(vf));
            acc_hi[c] = Q6_Vqf32_vadd_Vqf32Vqf32(acc_hi[c], Q6_V_hi_W(vf));
        }
    }
    HVX_Vector *vo = (HVX_Vector *)(j->attn_out + (size_t)h * hd);
    for (uint32_t c = 0; c < n_f16v; c++) {
        vo[2 * c + 0] = Q6_Vsf_equals_Vqf32(acc_lo[c]);
        vo[2 * c + 1] = Q6_Vsf_equals_Vqf32(acc_hi[c]);
    }
}

/* Batched (optional QK-Norm) + RoPE + KV-cache store + Causal GQA Attention worker:
 * 1. All 4 threads parallelize QK-Norm, RoPE, and FP16 KV-cache store across M tokens.
 * 2. Lightweight inline spin barrier -> all 4 threads run causal GQA over L2-hot KV cache! */
typedef struct gqa_attn_batch_job {
    hexrt_llm_ctx_t *ctx;
    float           *q_base;       /* [M, q_dim] */
    float           *k_base;       /* [M, kv_dim] */
    const float     *v_base;       /* [M, kv_dim] */
    const float     *q_norm;
    const float     *k_norm;
    const float     *rope_cos_sin;
    uint16_t        *k_cache;
    uint16_t        *v_cache;
    float           *attn_out_base;/* [M, q_dim] */
    float           *scores_base;
    uint16_t        *probs16_base;
    uint32_t         n_heads;
    uint32_t         n_kv_heads;
    uint32_t         head_dim;
    uint32_t         start_pos;    /* token m has seq_len = start_pos + m + 1 */
    uint32_t         M;
    uint32_t         max_seq;
    float            scale;
    float            rms_norm_eps;
    int              rope_neox;
    inline_barrier_t bar;
    uint64_t         rope_us;
} gqa_attn_batch_job_t;

__attribute__((noinline))
static void hvx_gqa_attn_batch_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    gqa_attn_batch_job_t *bj = (gqa_attn_batch_job_t *)arg;
    const uint32_t gqa_ratio = bj->n_heads / bj->n_kv_heads;
    const uint32_t q_dim     = bj->n_heads * bj->head_dim;
    const uint32_t kv_dim    = bj->n_kv_heads * bj->head_dim;

    /* 1. 4-thread parallel optional QK-Norm + RoPE + FP16 KV-cache store across M tokens */
    uint64_t tr0 = (tid == 0) ? qtimer_us() : 0;
    for (uint32_t m = tid; m < bj->M; m += n_threads) {
        float *qm = bj->q_base + (size_t)m * q_dim;
        float *km = bj->k_base + (size_t)m * kv_dim;
        const float *vm = bj->v_base + (size_t)m * kv_dim;
        if (bj->q_norm && bj->k_norm) {
            for (uint32_t h = 0; h < bj->n_heads; h++) {
                hvx_rmsnorm_f32(qm + (size_t)h * bj->head_dim, bj->q_norm,
                                qm + (size_t)h * bj->head_dim, bj->head_dim, bj->rms_norm_eps);
            }
            for (uint32_t h = 0; h < bj->n_kv_heads; h++) {
                hvx_rmsnorm_f32(km + (size_t)h * bj->head_dim, bj->k_norm,
                                km + (size_t)h * bj->head_dim, bj->head_dim, bj->rms_norm_eps);
            }
        }
        uint32_t pos = bj->start_pos + m;
        const float *rp = bj->rope_cos_sin + (size_t)pos * bj->head_dim;
        hvx_rope_heads_f32(qm, rp, bj->n_heads,    bj->head_dim, bj->rope_neox);
        hvx_rope_heads_f32(km, rp, bj->n_kv_heads, bj->head_dim, bj->rope_neox);
        hvx_store_kv_f16(km, vm, bj->k_cache, bj->v_cache, pos, bj->max_seq, bj->n_kv_heads, bj->head_dim);
    }
    inline_barrier_wait(&bj->bar, n_threads);
    if (tid == 0) bj->rope_us = qtimer_us() - tr0;

    /* 2. Batched causal GQA Attention */
    const uint32_t s_stride  = (bj->max_seq + 63u) & ~63u;
    const HVX_Vector v_scale = vsplat_f32(bj->scale);
    float    *scores_4  = bj->scores_base  + (size_t)tid * 4u * s_stride;
    uint16_t *probs16_4 = bj->probs16_base + (size_t)tid * 4u * s_stride;

    gqa_attn_job_t j;
    j.ctx          = bj->ctx;
    j.k_cache      = bj->k_cache;
    j.v_cache      = bj->v_cache;
    j.scores_base  = bj->scores_base;
    j.probs16_base = bj->probs16_base;
    j.n_heads      = bj->n_heads;
    j.n_kv_heads   = bj->n_kv_heads;
    j.head_dim     = bj->head_dim;
    j.max_seq      = bj->max_seq;
    j.scale        = bj->scale;

    const uint32_t full_kv = (bj->n_kv_heads / n_threads) * n_threads;
    for (uint32_t kv_h = tid; kv_h < full_kv; kv_h += n_threads) {
        uint32_t h0 = kv_h * gqa_ratio;
        uint32_t h_end = h0 + gqa_ratio;
        for (uint32_t m = 0; m < bj->M; m++) {
            j.q        = bj->q_base        + (size_t)m * q_dim;
            j.attn_out = bj->attn_out_base + (size_t)m * q_dim;
            j.seq_len  = bj->start_pos + m + 1u;
            uint32_t h = h0;
            if (bj->head_dim == 128u) {
                for (; h + 3u < h_end; h += 4u) {
                    hvx_gqa_attn_4q_hd128(&j, tid, kv_h, h, scores_4, probs16_4, v_scale);
                }
            }
            for (; h < h_end; h++) {
                hvx_gqa_attn_single_q(&j, tid, h, kv_h, scores_4, probs16_4, v_scale);
            }
        }
    }

    /* Remaining KV heads (e.g. 5th KV head on 4 threads): stripe across M tokens so EVERY
     * thread still executes the fast 4Q-shared hd=128 kernel with balanced causal triangle work! */
    for (uint32_t kv_h = full_kv; kv_h < bj->n_kv_heads; kv_h++) {
        uint32_t h0 = kv_h * gqa_ratio;
        uint32_t h_end = h0 + gqa_ratio;
        for (uint32_t m = tid; m < bj->M; m += n_threads) {
            j.q        = bj->q_base        + (size_t)m * q_dim;
            j.attn_out = bj->attn_out_base + (size_t)m * q_dim;
            j.seq_len  = bj->start_pos + m + 1u;
            uint32_t h = h0;
            if (bj->head_dim == 128u) {
                for (; h + 3u < h_end; h += 4u) {
                    hvx_gqa_attn_4q_hd128(&j, tid, kv_h, h, scores_4, probs16_4, v_scale);
                }
            }
            for (; h < h_end; h++) {
                hvx_gqa_attn_single_q(&j, tid, h, kv_h, scores_4, probs16_4, v_scale);
            }
        }
    }
}

static void hvx_gqa_attn_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    const gqa_attn_job_t *j = (const gqa_attn_job_t *)arg;
    const uint32_t gqa_ratio = j->n_heads / j->n_kv_heads;
    const uint32_t s_stride  = (j->max_seq + 63u) & ~63u;
    const HVX_Vector v_scale = vsplat_f32(j->scale);
    float    *scores_4  = j->scores_base  + (size_t)tid * 4u * s_stride;
    uint16_t *probs16_4 = j->probs16_base + (size_t)tid * 4u * s_stride;

    /* Assign full KV-head groups across threads (4x K/V reuse when head_dim==128 && gqa>=4) */
    const uint32_t full_kv = (j->n_kv_heads / n_threads) * n_threads;
    for (uint32_t kv_h = tid; kv_h < full_kv; kv_h += n_threads) {
        uint32_t h0 = kv_h * gqa_ratio;
        uint32_t h_end = h0 + gqa_ratio;
        uint32_t h = h0;
        if (j->head_dim == 128u) {
            for (; h + 3u < h_end; h += 4u) {
                hvx_gqa_attn_4q_hd128(j, tid, kv_h, h, scores_4, probs16_4, v_scale);
            }
        }
        for (; h < h_end; h++) {
            hvx_gqa_attn_single_q(j, tid, h, kv_h, scores_4, probs16_4, v_scale);
        }
    }

    /* Evenly balance remaining KV heads' Q heads across all threads (e.g. 5th KV head on 4 threads) */
    const uint32_t rem_h0 = full_kv * gqa_ratio;
    for (uint32_t h = rem_h0 + tid; h < j->n_heads; h += n_threads) {
        hvx_gqa_attn_single_q(j, tid, h, h / gqa_ratio, scores_4, probs16_4, v_scale);
    }
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 5b: Symmetric INT8 (Q8_0) KV Cache + vrmpy GQA Attention
 *
 * Buffer layout per K or V cache (packed inside existing k_cache / v_cache DMA-BUF):
 *   1. Data:   [n_kv_heads, max_seq, head_dim] signed int8_t (head-major, contiguous across pos)
 *   2. Scales: [n_kv_heads, max_seq] float, placed at 128B-aligned offset after data
 *              scale = max(|x|) / 127.0f (0.0f if max(|x|) <= 1e-8f)
 * ============================================================================ */

static inline size_t kv_cache_q8_data_bytes(uint32_t n_kv_heads, uint32_t max_seq, uint32_t head_dim) {
    return ((size_t)n_kv_heads * max_seq * head_dim + 127u) & ~(size_t)127u;
}

static inline size_t kv_cache_q8_total_bytes(uint32_t n_kv_heads, uint32_t max_seq, uint32_t head_dim) {
    size_t db = kv_cache_q8_data_bytes(n_kv_heads, max_seq, head_dim);
    size_t sb = ((size_t)n_kv_heads * max_seq * sizeof(float) + 127u) & ~(size_t)127u;
    return db + sb;
}

/* 2-to-1 int32 butterfly fold: lo half gets adjacent-pair sums of `a`, hi half gets adjacent-pair sums of `b` */
static inline HVX_Vector hvx_fold2_i32(HVX_Vector a, HVX_Vector b) {
    HVX_VectorPair d = Q6_W_vdeal_VVR(b, a, -4);
    return Q6_Vw_vadd_VwVw(Q6_V_lo_W(d), Q6_V_hi_W(d));
}

/* Independent horizontal sum of lower 16 int32 words (0..15) and upper 16 int32 words (16..31) */
static inline void hvx_hsum_i32_halves(HVX_Vector v, int32_t *lo_sum, int32_t *hi_sum) {
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 32));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 16));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 8));
    v = Q6_Vw_vadd_VwVw(v, Q6_V_vror_VR(v, 4));
    *lo_sum = Q6_R_vextract_VR(v, 0);
    *hi_sum = Q6_R_vextract_VR(v, 64);
}

/* Symmetric per-head INT8 quantization for head_dim=128 (returns linear int8[128] HVX vector + scale) */
static inline HVX_Vector hvx_quant_head_i8_128(const float * restrict x, float *out_scale) {
    const HVX_Vector *vx = (const HVX_Vector *)x;
    HVX_Vector v0 = vx[0], v1 = vx[1], v2 = vx[2], v3 = vx[3];
    HVX_Vector vm = Q6_Vsf_vmax_VsfVsf(
        Q6_Vsf_vmax_VsfVsf(hvx_abs_f32(v0), hvx_abs_f32(v1)),
        Q6_Vsf_vmax_VsfVsf(hvx_abs_f32(v2), hvx_abs_f32(v3)));
    float am = hvx_hmax_f32(vm);
    if (am <= 1e-8f) {
        *out_scale = 0.0f;
        return Q6_V_vzero();
    }
    *out_scale = am * (1.0f / 127.0f);
    const HVX_Vector v_invs = vsplat_f32(127.0f / am);
    const HVX_Vector v_lo   = vsplat_f32(-127.0f);
    const HVX_Vector v_hi   = vsplat_f32(127.0f);

    HVX_Vector f0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, v_invs))));
    HVX_Vector f1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, v_invs))));
    HVX_Vector f2 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v2, v_invs))));
    HVX_Vector f3 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v3, v_invs))));

    HVX_Vector w0 = hvx_round_f32_to_i32(f0);
    HVX_Vector w1 = hvx_round_f32_to_i32(f1);
    HVX_Vector w2 = hvx_round_f32_to_i32(f2);
    HVX_Vector w3 = hvx_round_f32_to_i32(f3);

    HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(w1, w0);
    HVX_Vector h23 = Q6_Vh_vpack_VwVw_sat(w3, w2);
    return Q6_Vb_vpack_VhVh_sat(h23, h01);
}

/* Symmetric per-head INT8 quantization for head_dim=64 (returns duplicated [q[0..63], q[0..63]] + scale) */
static inline HVX_Vector hvx_quant_head_i8_64_dup(const float * restrict x, float *out_scale) {
    const HVX_Vector *vx = (const HVX_Vector *)x;
    HVX_Vector v0 = vx[0], v1 = vx[1];
    float am = hvx_hmax_f32(Q6_Vsf_vmax_VsfVsf(hvx_abs_f32(v0), hvx_abs_f32(v1)));
    if (am <= 1e-8f) {
        *out_scale = 0.0f;
        return Q6_V_vzero();
    }
    *out_scale = am * (1.0f / 127.0f);
    const HVX_Vector v_invs = vsplat_f32(127.0f / am);
    const HVX_Vector v_lo   = vsplat_f32(-127.0f);
    const HVX_Vector v_hi   = vsplat_f32(127.0f);

    HVX_Vector f0 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v0, v_invs))));
    HVX_Vector f1 = Q6_Vsf_vmax_VsfVsf(v_lo, Q6_Vsf_vmin_VsfVsf(v_hi, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(v1, v_invs))));

    HVX_Vector w0 = hvx_round_f32_to_i32(f0);
    HVX_Vector w1 = hvx_round_f32_to_i32(f1);

    HVX_Vector h01 = Q6_Vh_vpack_VwVw_sat(w1, w0);
    return Q6_Vb_vpack_VhVh_sat(h01, h01);
}

/* Store K and V for one token position into head-major symmetric Q8_0 KV cache */
static void hvx_store_kv_q8(
    const float * restrict k_f32,
    const float * restrict v_f32,
    uint8_t     * restrict k_cache,
    uint8_t     * restrict v_cache,
    uint32_t pos,
    uint32_t max_seq,
    uint32_t n_kv_heads,
    uint32_t head_dim)
{
    const size_t data_bytes  = kv_cache_q8_data_bytes(n_kv_heads, max_seq, head_dim);
    int8_t      *k_data      = (int8_t *)k_cache;
    int8_t      *v_data      = (int8_t *)v_cache;
    float       *k_scales    = (float *)(k_cache + data_bytes);
    float       *v_scales    = (float *)(v_cache + data_bytes);
    const size_t head_stride = (size_t)max_seq * head_dim;

    if (head_dim == 128u) {
        for (uint32_t kv_h = 0; kv_h < n_kv_heads; kv_h++) {
            float ks, vs;
            HVX_Vector qk = hvx_quant_head_i8_128(k_f32 + (size_t)kv_h * 128u, &ks);
            HVX_Vector qv = hvx_quant_head_i8_128(v_f32 + (size_t)kv_h * 128u, &vs);
            const size_t off = (size_t)kv_h * head_stride + (size_t)pos * 128u;
            *(HVX_Vector *)(k_data + off) = qk;
            *(HVX_Vector *)(v_data + off) = qv;
            k_scales[(size_t)kv_h * max_seq + pos] = ks;
            v_scales[(size_t)kv_h * max_seq + pos] = vs;
        }
    } else if (head_dim == 64u) {
        int8_t tmp_k[128] __attribute__((aligned(128)));
        int8_t tmp_v[128] __attribute__((aligned(128)));
        for (uint32_t kv_h = 0; kv_h < n_kv_heads; kv_h++) {
            float ks, vs;
            HVX_Vector qk = hvx_quant_head_i8_64_dup(k_f32 + (size_t)kv_h * 64u, &ks);
            HVX_Vector qv = hvx_quant_head_i8_64_dup(v_f32 + (size_t)kv_h * 64u, &vs);
            *(HVX_Vector *)tmp_k = qk;
            *(HVX_Vector *)tmp_v = qv;
            const size_t off = (size_t)kv_h * head_stride + (size_t)pos * 64u;
            memcpy(k_data + off, tmp_k, 64u);
            memcpy(v_data + off, tmp_v, 64u);
            k_scales[(size_t)kv_h * max_seq + pos] = ks;
            v_scales[(size_t)kv_h * max_seq + pos] = vs;
        }
    } else {
        for (uint32_t kv_h = 0; kv_h < n_kv_heads; kv_h++) {
            const float *kh = k_f32 + (size_t)kv_h * head_dim;
            const float *vh = v_f32 + (size_t)kv_h * head_dim;
            const size_t off = (size_t)kv_h * head_stride + (size_t)pos * head_dim;
            int8_t *kd = k_data + off;
            int8_t *vd = v_data + off;
            float kam = hvx_absmax_f32(kh, head_dim);
            float vam = hvx_absmax_f32(vh, head_dim);
            float ks   = (kam > 1e-8f) ? (kam * (1.0f / 127.0f)) : 0.0f;
            float vs   = (vam > 1e-8f) ? (vam * (1.0f / 127.0f)) : 0.0f;
            float kinv = (kam > 1e-8f) ? (127.0f / kam) : 0.0f;
            float vinv = (vam > 1e-8f) ? (127.0f / vam) : 0.0f;
            for (uint32_t d = 0; d < head_dim; d++) {
                float fk = kh[d] * kinv;
                if (fk > 127.0f) fk = 127.0f; else if (fk < -127.0f) fk = -127.0f;
                kd[d] = (int8_t)((fk >= 0.0f) ? (int32_t)(fk + 0.5f) : (int32_t)(fk - 0.5f));
                float fv = vh[d] * vinv;
                if (fv > 127.0f) fv = 127.0f; else if (fv < -127.0f) fv = -127.0f;
                vd[d] = (int8_t)((fv >= 0.0f) ? (int32_t)(fv + 0.5f) : (int32_t)(fv - 0.5f));
            }
            k_scales[(size_t)kv_h * max_seq + pos] = ks;
            v_scales[(size_t)kv_h * max_seq + pos] = vs;
        }
    }
    asm volatile(" syncht\n" : : : "memory");
}

/* Numerically stable HVX Softmax fused with per-token V scale: scores[t] = softmax(scores)[t] * v_scales[t] */
static inline void hvx_softmax_mul_scales_f32(
    float       * restrict scores,
    const float * restrict v_scales,
    uint32_t seq_len,
    float    max_s)
{
    const uint32_t nvec_s   = seq_len / VLEN_F32;
    const HVX_Vector v_maxs = vsplat_f32(max_s);
    HVX_Vector *vsc = (HVX_Vector *)scores;
    HVX_Vector v_sum = Q6_V_vzero();
    for (uint32_t v = 0; v < nvec_s; v++) {
        HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vsc[v], v_maxs));
        HVX_Vector e    = hvx_exp_f32(diff);
        vsc[v] = e;
        v_sum = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, v_f32_to_qf32(e));
    }
    float sum_p = (nvec_s > 0) ? hvx_hsum_qf32(v_sum) : 0.0f;
    for (uint32_t t = nvec_s * VLEN_F32; t < seq_len; t++) {
        float e = fast_expf(scores[t] - max_s);
        scores[t] = e;
        sum_p += e;
    }
    float inv_sum = 1.0f / sum_p;
    HVX_Vector v_invs = vsplat_f32(inv_sum);
    for (uint32_t v = 0; v < nvec_s; v++) {
        HVX_Vector vs = *(const HVX_UVector *)(v_scales + (size_t)v * VLEN_F32);
        HVX_Vector p  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vsc[v], v_invs));
        vsc[v]        = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(p, vs));
    }
    for (uint32_t t = nvec_s * VLEN_F32; t < seq_len; t++) {
        scores[t] = (scores[t] * inv_sum) * v_scales[t];
    }
}

typedef struct gqa_attn_q8_job {
    hexrt_llm_ctx_t *ctx;
    const float     *q;
    const uint8_t   *k_cache;
    const uint8_t   *v_cache;
    float           *attn_out;
    float           *scores_base; /* [MAX_WORKERS * 4 * s_stride] */
    uint32_t         n_heads;
    uint32_t         n_kv_heads;
    uint32_t         head_dim;
    uint32_t         seq_len;     /* pos + 1 */
    uint32_t         max_seq;
    float            scale;       /* 1 / sqrt(head_dim) */
} gqa_attn_q8_job_t;

/* Fold 8 consecutive INT8 K tokens (hd=128) into 1 int32 vector per Q head using HVX vrmpy */
static inline void hvx_qk_q8_dot8_4q_hd128(
    const HVX_Vector * restrict kb,
    HVX_Vector q0, HVX_Vector q1, HVX_Vector q2, HVX_Vector q3,
    HVX_Vector *out0, HVX_Vector *out1, HVX_Vector *out2, HVX_Vector *out3)
{
    HVX_Vector f4_0, f4_1, f4_2, f4_3;
    for (uint32_t half = 0; half < 2u; half++) {
        const HVX_Vector *kh = kb + (size_t)half * 4u;
        HVX_Vector k0 = kh[0], k1 = kh[1];
        HVX_Vector p0 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(q0, k0), Q6_Vw_vrmpy_VbVb(q0, k1));
        HVX_Vector p1 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(q1, k0), Q6_Vw_vrmpy_VbVb(q1, k1));
        HVX_Vector p2 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(q2, k0), Q6_Vw_vrmpy_VbVb(q2, k1));
        HVX_Vector p3 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(q3, k0), Q6_Vw_vrmpy_VbVb(q3, k1));

        k0 = kh[2]; k1 = kh[3];
        HVX_Vector r0 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(q0, k0), Q6_Vw_vrmpy_VbVb(q0, k1));
        HVX_Vector r1 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(q1, k0), Q6_Vw_vrmpy_VbVb(q1, k1));
        HVX_Vector r2 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(q2, k0), Q6_Vw_vrmpy_VbVb(q2, k1));
        HVX_Vector r3 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(q3, k0), Q6_Vw_vrmpy_VbVb(q3, k1));

        if (half == 0u) {
            f4_0 = hvx_fold2_i32(p0, r0);
            f4_1 = hvx_fold2_i32(p1, r1);
            f4_2 = hvx_fold2_i32(p2, r2);
            f4_3 = hvx_fold2_i32(p3, r3);
        } else {
            *out0 = hvx_fold2_i32(f4_0, hvx_fold2_i32(p0, r0));
            *out1 = hvx_fold2_i32(f4_1, hvx_fold2_i32(p1, r1));
            *out2 = hvx_fold2_i32(f4_2, hvx_fold2_i32(p2, r2));
            *out3 = hvx_fold2_i32(f4_3, hvx_fold2_i32(p3, r3));
        }
    }
}

/* 4-Q-head batched Q8_0 GQA Attention for head_dim=128 */
__attribute__((noinline))
static void hvx_gqa_attn_q8_4q_hd128(
    const gqa_attn_q8_job_t *j,
    uint32_t                 kv_h,
    uint32_t                 h_base,
    float                   *scores_4)
{
    const uint32_t seq_len    = j->seq_len;
    const uint32_t s_stride   = (j->max_seq + 63u) & ~63u;
    const size_t   data_bytes = kv_cache_q8_data_bytes(j->n_kv_heads, j->max_seq, 128u);
    const size_t   kv_off     = (size_t)kv_h * j->max_seq * 128u;
    const size_t   sc_off     = (size_t)kv_h * j->max_seq;
    const HVX_Vector *k_base   = (const HVX_Vector *)(j->k_cache + kv_off);
    const HVX_Vector *v_base   = (const HVX_Vector *)(j->v_cache + kv_off);
    const float      *k_scales = (const float *)(j->k_cache + data_bytes) + sc_off;
    const float      *v_scales = (const float *)(j->v_cache + data_bytes) + sc_off;
    hex_l2fetch_bytes(k_base, (size_t)seq_len * 128u);

    float *sc0 = scores_4 + (size_t)0 * s_stride;
    float *sc1 = scores_4 + (size_t)1 * s_stride;
    float *sc2 = scores_4 + (size_t)2 * s_stride;
    float *sc3 = scores_4 + (size_t)3 * s_stride;

    float qs0, qs1, qs2, qs3;
    HVX_Vector q0 = hvx_quant_head_i8_128(j->q + (size_t)(h_base + 0u) * 128u, &qs0);
    HVX_Vector q1 = hvx_quant_head_i8_128(j->q + (size_t)(h_base + 1u) * 128u, &qs1);
    HVX_Vector q2 = hvx_quant_head_i8_128(j->q + (size_t)(h_base + 2u) * 128u, &qs2);
    HVX_Vector q3 = hvx_quant_head_i8_128(j->q + (size_t)(h_base + 3u) * 128u, &qs3);
    const float qe0 = qs0 * j->scale;
    const float qe1 = qs1 * j->scale;
    const float qe2 = qs2 * j->scale;
    const float qe3 = qs3 * j->scale;
    const HVX_Vector v_qe0 = vsplat_f32(qe0);
    const HVX_Vector v_qe1 = vsplat_f32(qe1);
    const HVX_Vector v_qe2 = vsplat_f32(qe2);
    const HVX_Vector v_qe3 = vsplat_f32(qe3);

    /* 1. Single pass over K using HVX vrmpy + 32-token int32 butterfly fold */
    HVX_Vector vm0 = vsplat_f32(-1e30f), vm1 = vm0, vm2 = vm0, vm3 = vm0;
    uint32_t t = 0;

    for (; t + 31u < seq_len; t += 32u) {
        HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3;
        HVX_Vector c0, c1, c2, c3, d0, d1, d2, d3;
        hvx_qk_q8_dot8_4q_hd128(k_base + (size_t)(t +  0u), q0, q1, q2, q3, &a0, &a1, &a2, &a3);
        hvx_qk_q8_dot8_4q_hd128(k_base + (size_t)(t +  8u), q0, q1, q2, q3, &b0, &b1, &b2, &b3);
        HVX_Vector h0 = hvx_fold2_i32(a0, b0);
        HVX_Vector h1 = hvx_fold2_i32(a1, b1);
        HVX_Vector h2 = hvx_fold2_i32(a2, b2);
        HVX_Vector h3 = hvx_fold2_i32(a3, b3);
        hvx_qk_q8_dot8_4q_hd128(k_base + (size_t)(t + 16u), q0, q1, q2, q3, &c0, &c1, &c2, &c3);
        hvx_qk_q8_dot8_4q_hd128(k_base + (size_t)(t + 24u), q0, q1, q2, q3, &d0, &d1, &d2, &d3);

        HVX_Vector ks_v = *(const HVX_UVector *)(k_scales + t);
        HVX_Vector f0 = Q6_Vsf_equals_Vw(hvx_fold2_i32(h0, hvx_fold2_i32(c0, d0)));
        HVX_Vector f1 = Q6_Vsf_equals_Vw(hvx_fold2_i32(h1, hvx_fold2_i32(c1, d1)));
        HVX_Vector f2 = Q6_Vsf_equals_Vw(hvx_fold2_i32(h2, hvx_fold2_i32(c2, d2)));
        HVX_Vector f3 = Q6_Vsf_equals_Vw(hvx_fold2_i32(h3, hvx_fold2_i32(c3, d3)));

        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe0))));
        HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe1))));
        HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe2))));
        HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe3))));

        *(HVX_Vector *)(sc0 + t) = s0; vm0 = Q6_Vsf_vmax_VsfVsf(vm0, s0);
        *(HVX_Vector *)(sc1 + t) = s1; vm1 = Q6_Vsf_vmax_VsfVsf(vm1, s1);
        *(HVX_Vector *)(sc2 + t) = s2; vm2 = Q6_Vsf_vmax_VsfVsf(vm2, s2);
        *(HVX_Vector *)(sc3 + t) = s3; vm3 = Q6_Vsf_vmax_VsfVsf(vm3, s3);
    }

    float m0 = hvx_hmax_f32(vm0);
    float m1 = hvx_hmax_f32(vm1);
    float m2 = hvx_hmax_f32(vm2);
    float m3 = hvx_hmax_f32(vm3);

    for (; t < seq_len; t++) {
        HVX_Vector kt = k_base[t];
        float ks = k_scales[t];
        float s0 = (float)hvx_hsum_i32(Q6_Vw_vrmpy_VbVb(q0, kt)) * (qe0 * ks);
        float s1 = (float)hvx_hsum_i32(Q6_Vw_vrmpy_VbVb(q1, kt)) * (qe1 * ks);
        float s2 = (float)hvx_hsum_i32(Q6_Vw_vrmpy_VbVb(q2, kt)) * (qe2 * ks);
        float s3 = (float)hvx_hsum_i32(Q6_Vw_vrmpy_VbVb(q3, kt)) * (qe3 * ks);
        sc0[t] = s0; if (s0 > m0) m0 = s0;
        sc1[t] = s1; if (s1 > m1) m1 = s1;
        sc2[t] = s2; if (s2 > m2) m2 = s2;
        sc3[t] = s3; if (s3 > m3) m3 = s3;
    }

    /* Prefetch V BEFORE running 4x Softmax so V streams into L2 while exp() runs */
    hex_l2fetch_bytes(v_base, (size_t)seq_len * 128u);

    /* 2. Softmax * v_scale[t] in FP32 (in-place in sc0..sc3) */
    hvx_softmax_mul_scales_f32(sc0, v_scales, seq_len, m0);
    hvx_softmax_mul_scales_f32(sc1, v_scales, seq_len, m1);
    hvx_softmax_mul_scales_f32(sc2, v_scales, seq_len, m2);
    hvx_softmax_mul_scales_f32(sc3, v_scales, seq_len, m3);

    /* 3. Linear INT8 -> FP32 unpack & weighted V-accumulation for all 4 Q heads */
    const HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector a00 = vzero, a01 = vzero, a02 = vzero, a03 = vzero;
    HVX_Vector a10 = vzero, a11 = vzero, a12 = vzero, a13 = vzero;
    HVX_Vector a20 = vzero, a21 = vzero, a22 = vzero, a23 = vzero;
    HVX_Vector a30 = vzero, a31 = vzero, a32 = vzero, a33 = vzero;

    for (uint32_t ti = 0; ti < seq_len; ti++) {
        HVX_VectorPair vh   = Q6_Wh_vunpack_Vb(v_base[ti]);
        HVX_VectorPair vw01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vh));
        HVX_VectorPair vw23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vh));
        HVX_Vector vf0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01));
        HVX_Vector vf1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01));
        HVX_Vector vf2 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vw23));
        HVX_Vector vf3 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vw23));

        HVX_Vector w0 = vsplat_f32(sc0[ti]);
        a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(vf0, w0));
        a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(vf1, w0));
        a02 = Q6_Vqf32_vadd_Vqf32Vqf32(a02, Q6_Vqf32_vmpy_VsfVsf(vf2, w0));
        a03 = Q6_Vqf32_vadd_Vqf32Vqf32(a03, Q6_Vqf32_vmpy_VsfVsf(vf3, w0));

        HVX_Vector w1 = vsplat_f32(sc1[ti]);
        a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(vf0, w1));
        a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(vf1, w1));
        a12 = Q6_Vqf32_vadd_Vqf32Vqf32(a12, Q6_Vqf32_vmpy_VsfVsf(vf2, w1));
        a13 = Q6_Vqf32_vadd_Vqf32Vqf32(a13, Q6_Vqf32_vmpy_VsfVsf(vf3, w1));

        HVX_Vector w2 = vsplat_f32(sc2[ti]);
        a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(vf0, w2));
        a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(vf1, w2));
        a22 = Q6_Vqf32_vadd_Vqf32Vqf32(a22, Q6_Vqf32_vmpy_VsfVsf(vf2, w2));
        a23 = Q6_Vqf32_vadd_Vqf32Vqf32(a23, Q6_Vqf32_vmpy_VsfVsf(vf3, w2));

        HVX_Vector w3 = vsplat_f32(sc3[ti]);
        a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(vf0, w3));
        a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(vf1, w3));
        a32 = Q6_Vqf32_vadd_Vqf32Vqf32(a32, Q6_Vqf32_vmpy_VsfVsf(vf2, w3));
        a33 = Q6_Vqf32_vadd_Vqf32Vqf32(a33, Q6_Vqf32_vmpy_VsfVsf(vf3, w3));
    }

    HVX_Vector *vo0 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 0u) * 128u);
    HVX_Vector *vo1 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 1u) * 128u);
    HVX_Vector *vo2 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 2u) * 128u);
    HVX_Vector *vo3 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 3u) * 128u);
    vo0[0] = Q6_Vsf_equals_Vqf32(a00); vo0[1] = Q6_Vsf_equals_Vqf32(a01);
    vo0[2] = Q6_Vsf_equals_Vqf32(a02); vo0[3] = Q6_Vsf_equals_Vqf32(a03);
    vo1[0] = Q6_Vsf_equals_Vqf32(a10); vo1[1] = Q6_Vsf_equals_Vqf32(a11);
    vo1[2] = Q6_Vsf_equals_Vqf32(a12); vo1[3] = Q6_Vsf_equals_Vqf32(a13);
    vo2[0] = Q6_Vsf_equals_Vqf32(a20); vo2[1] = Q6_Vsf_equals_Vqf32(a21);
    vo2[2] = Q6_Vsf_equals_Vqf32(a22); vo2[3] = Q6_Vsf_equals_Vqf32(a23);
    vo3[0] = Q6_Vsf_equals_Vqf32(a30); vo3[1] = Q6_Vsf_equals_Vqf32(a31);
    vo3[2] = Q6_Vsf_equals_Vqf32(a32); vo3[3] = Q6_Vsf_equals_Vqf32(a33);
}

/* Fold 8 consecutive INT8 K tokens (hd=64, 4x 128B token pairs) into 1 int32 vector per Q head */
static inline void hvx_qk_q8_dot8_4q_hd64(
    const int8_t * restrict kb,
    HVX_Vector q0, HVX_Vector q1, HVX_Vector q2, HVX_Vector q3,
    HVX_Vector *out0, HVX_Vector *out1, HVX_Vector *out2, HVX_Vector *out3)
{
    HVX_Vector kp0 = *(const HVX_UVector *)(kb +   0u);
    HVX_Vector kp1 = *(const HVX_UVector *)(kb + 128u);
    HVX_Vector kp2 = *(const HVX_UVector *)(kb + 256u);
    HVX_Vector kp3 = *(const HVX_UVector *)(kb + 384u);

    #define FOLD8_HD64(qv, dst) do { \
        HVX_Vector f03 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb((qv), kp0), Q6_Vw_vrmpy_VbVb((qv), kp1)); \
        HVX_Vector f47 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb((qv), kp2), Q6_Vw_vrmpy_VbVb((qv), kp3)); \
        (dst) = hvx_fold2_i32(f03, f47); \
    } while (0)

    FOLD8_HD64(q0, *out0);
    FOLD8_HD64(q1, *out1);
    FOLD8_HD64(q2, *out2);
    FOLD8_HD64(q3, *out3);
    #undef FOLD8_HD64
}

/* 4-Q-head batched Q8_0 GQA Attention for head_dim=64 (2 tokens per 128B HVX load) */
__attribute__((noinline))
static void hvx_gqa_attn_q8_4q_hd64(
    const gqa_attn_q8_job_t *j,
    uint32_t                 kv_h,
    uint32_t                 h_base,
    float                   *scores_4)
{
    const uint32_t seq_len    = j->seq_len;
    const uint32_t s_stride   = (j->max_seq + 63u) & ~63u;
    const size_t   data_bytes = kv_cache_q8_data_bytes(j->n_kv_heads, j->max_seq, 64u);
    const size_t   kv_off     = (size_t)kv_h * j->max_seq * 64u;
    const size_t   sc_off     = (size_t)kv_h * j->max_seq;
    const int8_t  *k_data     = (const int8_t *)(j->k_cache + kv_off);
    const int8_t  *v_data     = (const int8_t *)(j->v_cache + kv_off);
    const float   *k_scales   = (const float *)(j->k_cache + data_bytes) + sc_off;
    const float   *v_scales   = (const float *)(j->v_cache + data_bytes) + sc_off;
    hex_l2fetch_bytes(k_data, (size_t)seq_len * 64u);

    float *sc0 = scores_4 + (size_t)0 * s_stride;
    float *sc1 = scores_4 + (size_t)1 * s_stride;
    float *sc2 = scores_4 + (size_t)2 * s_stride;
    float *sc3 = scores_4 + (size_t)3 * s_stride;

    float qs0, qs1, qs2, qs3;
    HVX_Vector q0 = hvx_quant_head_i8_64_dup(j->q + (size_t)(h_base + 0u) * 64u, &qs0);
    HVX_Vector q1 = hvx_quant_head_i8_64_dup(j->q + (size_t)(h_base + 1u) * 64u, &qs1);
    HVX_Vector q2 = hvx_quant_head_i8_64_dup(j->q + (size_t)(h_base + 2u) * 64u, &qs2);
    HVX_Vector q3 = hvx_quant_head_i8_64_dup(j->q + (size_t)(h_base + 3u) * 64u, &qs3);
    const float qe0 = qs0 * j->scale;
    const float qe1 = qs1 * j->scale;
    const float qe2 = qs2 * j->scale;
    const float qe3 = qs3 * j->scale;
    const HVX_Vector v_qe0 = vsplat_f32(qe0);
    const HVX_Vector v_qe1 = vsplat_f32(qe1);
    const HVX_Vector v_qe2 = vsplat_f32(qe2);
    const HVX_Vector v_qe3 = vsplat_f32(qe3);

    HVX_Vector vm0 = vsplat_f32(-1e30f), vm1 = vm0, vm2 = vm0, vm3 = vm0;
    uint32_t t = 0;

    for (; t + 31u < seq_len; t += 32u) {
        HVX_Vector a0, a1, a2, a3, b0, b1, b2, b3;
        HVX_Vector c0, c1, c2, c3, d0, d1, d2, d3;
        hvx_qk_q8_dot8_4q_hd64(k_data + (size_t)(t +  0u) * 64u, q0, q1, q2, q3, &a0, &a1, &a2, &a3);
        hvx_qk_q8_dot8_4q_hd64(k_data + (size_t)(t +  8u) * 64u, q0, q1, q2, q3, &b0, &b1, &b2, &b3);
        HVX_Vector h0 = hvx_fold2_i32(a0, b0);
        HVX_Vector h1 = hvx_fold2_i32(a1, b1);
        HVX_Vector h2 = hvx_fold2_i32(a2, b2);
        HVX_Vector h3 = hvx_fold2_i32(a3, b3);
        hvx_qk_q8_dot8_4q_hd64(k_data + (size_t)(t + 16u) * 64u, q0, q1, q2, q3, &c0, &c1, &c2, &c3);
        hvx_qk_q8_dot8_4q_hd64(k_data + (size_t)(t + 24u) * 64u, q0, q1, q2, q3, &d0, &d1, &d2, &d3);

        HVX_Vector ks_v = *(const HVX_UVector *)(k_scales + t);
        HVX_Vector f0 = Q6_Vsf_equals_Vw(hvx_fold2_i32(h0, hvx_fold2_i32(c0, d0)));
        HVX_Vector f1 = Q6_Vsf_equals_Vw(hvx_fold2_i32(h1, hvx_fold2_i32(c1, d1)));
        HVX_Vector f2 = Q6_Vsf_equals_Vw(hvx_fold2_i32(h2, hvx_fold2_i32(c2, d2)));
        HVX_Vector f3 = Q6_Vsf_equals_Vw(hvx_fold2_i32(h3, hvx_fold2_i32(c3, d3)));

        HVX_Vector s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f0, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe0))));
        HVX_Vector s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f1, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe1))));
        HVX_Vector s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f2, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe2))));
        HVX_Vector s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(f3, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe3))));

        *(HVX_Vector *)(sc0 + t) = s0; vm0 = Q6_Vsf_vmax_VsfVsf(vm0, s0);
        *(HVX_Vector *)(sc1 + t) = s1; vm1 = Q6_Vsf_vmax_VsfVsf(vm1, s1);
        *(HVX_Vector *)(sc2 + t) = s2; vm2 = Q6_Vsf_vmax_VsfVsf(vm2, s2);
        *(HVX_Vector *)(sc3 + t) = s3; vm3 = Q6_Vsf_vmax_VsfVsf(vm3, s3);
    }

    float m0 = hvx_hmax_f32(vm0);
    float m1 = hvx_hmax_f32(vm1);
    float m2 = hvx_hmax_f32(vm2);
    float m3 = hvx_hmax_f32(vm3);

    for (; t + 1u < seq_len; t += 2u) {
        HVX_Vector kp = *(const HVX_UVector *)(k_data + (size_t)t * 64u);
        float ksa = k_scales[t], ksb = k_scales[t + 1u];
        int32_t d_a, d_b;
        hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(q0, kp), &d_a, &d_b);
        float s0a = (float)d_a * (qe0 * ksa), s0b = (float)d_b * (qe0 * ksb);
        sc0[t] = s0a; sc0[t + 1u] = s0b; if (s0a > m0) m0 = s0a; if (s0b > m0) m0 = s0b;

        hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(q1, kp), &d_a, &d_b);
        float s1a = (float)d_a * (qe1 * ksa), s1b = (float)d_b * (qe1 * ksb);
        sc1[t] = s1a; sc1[t + 1u] = s1b; if (s1a > m1) m1 = s1a; if (s1b > m1) m1 = s1b;

        hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(q2, kp), &d_a, &d_b);
        float s2a = (float)d_a * (qe2 * ksa), s2b = (float)d_b * (qe2 * ksb);
        sc2[t] = s2a; sc2[t + 1u] = s2b; if (s2a > m2) m2 = s2a; if (s2b > m2) m2 = s2b;

        hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(q3, kp), &d_a, &d_b);
        float s3a = (float)d_a * (qe3 * ksa), s3b = (float)d_b * (qe3 * ksb);
        sc3[t] = s3a; sc3[t + 1u] = s3b; if (s3a > m3) m3 = s3a; if (s3b > m3) m3 = s3b;
    }

    if (t < seq_len) {
        int8_t ktmp[128] __attribute__((aligned(128)));
        memcpy(ktmp, k_data + (size_t)t * 64u, 64u);
        memset(ktmp + 64u, 0, 64u);
        HVX_Vector kt = *(const HVX_Vector *)ktmp;
        float ks = k_scales[t];
        int32_t d_a, d_unused;
        hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(q0, kt), &d_a, &d_unused);
        float s0 = (float)d_a * (qe0 * ks); sc0[t] = s0; if (s0 > m0) m0 = s0;
        hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(q1, kt), &d_a, &d_unused);
        float s1 = (float)d_a * (qe1 * ks); sc1[t] = s1; if (s1 > m1) m1 = s1;
        hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(q2, kt), &d_a, &d_unused);
        float s2 = (float)d_a * (qe2 * ks); sc2[t] = s2; if (s2 > m2) m2 = s2;
        hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(q3, kt), &d_a, &d_unused);
        float s3 = (float)d_a * (qe3 * ks); sc3[t] = s3; if (s3 > m3) m3 = s3;
    }

    hex_l2fetch_bytes(v_data, (size_t)seq_len * 64u);

    hvx_softmax_mul_scales_f32(sc0, v_scales, seq_len, m0);
    hvx_softmax_mul_scales_f32(sc1, v_scales, seq_len, m1);
    hvx_softmax_mul_scales_f32(sc2, v_scales, seq_len, m2);
    hvx_softmax_mul_scales_f32(sc3, v_scales, seq_len, m3);

    const HVX_Vector vzero = Q6_V_vzero();
    HVX_Vector a00 = vzero, a01 = vzero;
    HVX_Vector a10 = vzero, a11 = vzero;
    HVX_Vector a20 = vzero, a21 = vzero;
    HVX_Vector a30 = vzero, a31 = vzero;

    uint32_t ti = 0;
    for (; ti + 1u < seq_len; ti += 2u) {
        HVX_Vector v_pair = *(const HVX_UVector *)(v_data + (size_t)ti * 64u);
        HVX_VectorPair vh   = Q6_Wh_vunpack_Vb(v_pair);
        HVX_VectorPair vwa  = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vh));
        HVX_VectorPair vwb  = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vh));
        HVX_Vector fa0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vwa)), fa1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vwa));
        HVX_Vector fb0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vwb)), fb1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vwb));

        HVX_Vector w0a = vsplat_f32(sc0[ti]), w0b = vsplat_f32(sc0[ti + 1u]);
        a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fa0, w0a), Q6_Vqf32_vmpy_VsfVsf(fb0, w0b)));
        a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fa1, w0a), Q6_Vqf32_vmpy_VsfVsf(fb1, w0b)));

        HVX_Vector w1a = vsplat_f32(sc1[ti]), w1b = vsplat_f32(sc1[ti + 1u]);
        a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fa0, w1a), Q6_Vqf32_vmpy_VsfVsf(fb0, w1b)));
        a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fa1, w1a), Q6_Vqf32_vmpy_VsfVsf(fb1, w1b)));

        HVX_Vector w2a = vsplat_f32(sc2[ti]), w2b = vsplat_f32(sc2[ti + 1u]);
        a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fa0, w2a), Q6_Vqf32_vmpy_VsfVsf(fb0, w2b)));
        a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fa1, w2a), Q6_Vqf32_vmpy_VsfVsf(fb1, w2b)));

        HVX_Vector w3a = vsplat_f32(sc3[ti]), w3b = vsplat_f32(sc3[ti + 1u]);
        a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fa0, w3a), Q6_Vqf32_vmpy_VsfVsf(fb0, w3b)));
        a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_Vqf32_vmpy_VsfVsf(fa1, w3a), Q6_Vqf32_vmpy_VsfVsf(fb1, w3b)));
    }
    if (ti < seq_len) {
        int8_t vtmp[128] __attribute__((aligned(128)));
        memcpy(vtmp, v_data + (size_t)ti * 64u, 64u);
        memset(vtmp + 64u, 0, 64u);
        HVX_VectorPair vh  = Q6_Wh_vunpack_Vb(*(const HVX_Vector *)vtmp);
        HVX_VectorPair vwa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vh));
        HVX_Vector fa0 = Q6_Vsf_equals_Vw(Q6_V_lo_W(vwa)), fa1 = Q6_Vsf_equals_Vw(Q6_V_hi_W(vwa));

        HVX_Vector w0 = vsplat_f32(sc0[ti]);
        a00 = Q6_Vqf32_vadd_Vqf32Vqf32(a00, Q6_Vqf32_vmpy_VsfVsf(fa0, w0));
        a01 = Q6_Vqf32_vadd_Vqf32Vqf32(a01, Q6_Vqf32_vmpy_VsfVsf(fa1, w0));
        HVX_Vector w1 = vsplat_f32(sc1[ti]);
        a10 = Q6_Vqf32_vadd_Vqf32Vqf32(a10, Q6_Vqf32_vmpy_VsfVsf(fa0, w1));
        a11 = Q6_Vqf32_vadd_Vqf32Vqf32(a11, Q6_Vqf32_vmpy_VsfVsf(fa1, w1));
        HVX_Vector w2 = vsplat_f32(sc2[ti]);
        a20 = Q6_Vqf32_vadd_Vqf32Vqf32(a20, Q6_Vqf32_vmpy_VsfVsf(fa0, w2));
        a21 = Q6_Vqf32_vadd_Vqf32Vqf32(a21, Q6_Vqf32_vmpy_VsfVsf(fa1, w2));
        HVX_Vector w3 = vsplat_f32(sc3[ti]);
        a30 = Q6_Vqf32_vadd_Vqf32Vqf32(a30, Q6_Vqf32_vmpy_VsfVsf(fa0, w3));
        a31 = Q6_Vqf32_vadd_Vqf32Vqf32(a31, Q6_Vqf32_vmpy_VsfVsf(fa1, w3));
    }

    HVX_Vector *vo0 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 0u) * 64u);
    HVX_Vector *vo1 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 1u) * 64u);
    HVX_Vector *vo2 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 2u) * 64u);
    HVX_Vector *vo3 = (HVX_Vector *)(j->attn_out + (size_t)(h_base + 3u) * 64u);
    vo0[0] = Q6_Vsf_equals_Vqf32(a00); vo0[1] = Q6_Vsf_equals_Vqf32(a01);
    vo1[0] = Q6_Vsf_equals_Vqf32(a10); vo1[1] = Q6_Vsf_equals_Vqf32(a11);
    vo2[0] = Q6_Vsf_equals_Vqf32(a20); vo2[1] = Q6_Vsf_equals_Vqf32(a21);
    vo3[0] = Q6_Vsf_equals_Vqf32(a30); vo3[1] = Q6_Vsf_equals_Vqf32(a31);
}

/* Single-Q-head Q8_0 GQA Attention (supports head_dim=64, 128, and general multiples of 64 up to 256) */
__attribute__((noinline))
static void hvx_gqa_attn_q8_single_q(
    const gqa_attn_q8_job_t *j,
    uint32_t                 h,
    uint32_t                 kv_h,
    float                   *scores)
{
    const uint32_t hd         = j->head_dim;
    const uint32_t seq_len    = j->seq_len;
    const size_t   data_bytes = kv_cache_q8_data_bytes(j->n_kv_heads, j->max_seq, hd);
    const size_t   kv_off     = (size_t)kv_h * j->max_seq * hd;
    const size_t   sc_off     = (size_t)kv_h * j->max_seq;
    const int8_t  *k_data     = (const int8_t *)(j->k_cache + kv_off);
    const int8_t  *v_data     = (const int8_t *)(j->v_cache + kv_off);
    const float   *k_scales   = (const float *)(j->k_cache + data_bytes) + sc_off;
    const float   *v_scales   = (const float *)(j->v_cache + data_bytes) + sc_off;
    hex_l2fetch_bytes(k_data, (size_t)seq_len * hd);

    if (hd == 128u) {
        const HVX_Vector *k_base = (const HVX_Vector *)k_data;
        const HVX_Vector *v_base = (const HVX_Vector *)v_data;
        float qs;
        HVX_Vector qv = hvx_quant_head_i8_128(j->q + (size_t)h * 128u, &qs);
        const float qe = qs * j->scale;
        const HVX_Vector v_qe = vsplat_f32(qe);

        HVX_Vector v_maxs = vsplat_f32(-1e30f);
        HVX_Vector h4[8];
        uint32_t t = 0;
        for (; t + 31u < seq_len; t += 32u) {
            for (uint32_t s = 0; s < 8u; s++) {
                const HVX_Vector *kh = k_base + (size_t)(t + 4u * s);
                HVX_Vector p0 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(qv, kh[0]), Q6_Vw_vrmpy_VbVb(qv, kh[1]));
                HVX_Vector p1 = hvx_fold2_i32(Q6_Vw_vrmpy_VbVb(qv, kh[2]), Q6_Vw_vrmpy_VbVb(qv, kh[3]));
                h4[s] = hvx_fold2_i32(p0, p1);
            }
            HVX_Vector a0 = hvx_fold2_i32(h4[0], h4[1]);
            HVX_Vector a1 = hvx_fold2_i32(h4[2], h4[3]);
            HVX_Vector a2 = hvx_fold2_i32(h4[4], h4[5]);
            HVX_Vector a3 = hvx_fold2_i32(h4[6], h4[7]);
            HVX_Vector df = Q6_Vsf_equals_Vw(hvx_fold2_i32(hvx_fold2_i32(a0, a1), hvx_fold2_i32(a2, a3)));
            HVX_Vector ks_v = *(const HVX_UVector *)(k_scales + t);
            HVX_Vector s32  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(df, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe))));
            *(HVX_Vector *)(scores + t) = s32;
            v_maxs = Q6_Vsf_vmax_VsfVsf(v_maxs, s32);
        }
        float max_s = hvx_hmax_f32(v_maxs);
        for (; t < seq_len; t++) {
            float s = (float)hvx_hsum_i32(Q6_Vw_vrmpy_VbVb(qv, k_base[t])) * (qe * k_scales[t]);
            scores[t] = s;
            if (s > max_s) max_s = s;
        }

        hex_l2fetch_bytes(v_base, (size_t)seq_len * 128u);
        hvx_softmax_mul_scales_f32(scores, v_scales, seq_len, max_s);

        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero(), a2 = Q6_V_vzero(), a3 = Q6_V_vzero();
        for (uint32_t ti = 0; ti < seq_len; ti++) {
            float w = scores[ti];
            if (w == 0.0f) continue;
            HVX_Vector vw = vsplat_f32(w);
            HVX_VectorPair vh   = Q6_Wh_vunpack_Vb(v_base[ti]);
            HVX_VectorPair vw01 = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vh));
            HVX_VectorPair vw23 = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vh));
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vw01)), vw));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vw01)), vw));
            a2 = Q6_Vqf32_vadd_Vqf32Vqf32(a2, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vw23)), vw));
            a3 = Q6_Vqf32_vadd_Vqf32Vqf32(a3, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vw23)), vw));
        }
        HVX_Vector *vo = (HVX_Vector *)(j->attn_out + (size_t)h * 128u);
        vo[0] = Q6_Vsf_equals_Vqf32(a0); vo[1] = Q6_Vsf_equals_Vqf32(a1);
        vo[2] = Q6_Vsf_equals_Vqf32(a2); vo[3] = Q6_Vsf_equals_Vqf32(a3);
        return;
    }

    if (hd == 64u) {
        float qs;
        HVX_Vector qv = hvx_quant_head_i8_64_dup(j->q + (size_t)h * 64u, &qs);
        const float qe = qs * j->scale;
        const HVX_Vector v_qe = vsplat_f32(qe);

        HVX_Vector v_maxs = vsplat_f32(-1e30f);
        HVX_Vector h4[8];
        uint32_t t = 0;
        for (; t + 31u < seq_len; t += 32u) {
            for (uint32_t s = 0; s < 8u; s++) {
                const int8_t *kp = k_data + (size_t)(t + 4u * s) * 64u;
                HVX_Vector d01 = Q6_Vw_vrmpy_VbVb(qv, *(const HVX_UVector *)(kp + 0u));
                HVX_Vector d23 = Q6_Vw_vrmpy_VbVb(qv, *(const HVX_UVector *)(kp + 128u));
                h4[s] = hvx_fold2_i32(d01, d23);
            }
            HVX_Vector a0 = hvx_fold2_i32(h4[0], h4[1]);
            HVX_Vector a1 = hvx_fold2_i32(h4[2], h4[3]);
            HVX_Vector a2 = hvx_fold2_i32(h4[4], h4[5]);
            HVX_Vector a3 = hvx_fold2_i32(h4[6], h4[7]);
            HVX_Vector df = Q6_Vsf_equals_Vw(hvx_fold2_i32(hvx_fold2_i32(a0, a1), hvx_fold2_i32(a2, a3)));
            HVX_Vector ks_v = *(const HVX_UVector *)(k_scales + t);
            HVX_Vector s32  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(df, Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(ks_v, v_qe))));
            *(HVX_Vector *)(scores + t) = s32;
            v_maxs = Q6_Vsf_vmax_VsfVsf(v_maxs, s32);
        }
        float max_s = hvx_hmax_f32(v_maxs);
        for (; t + 1u < seq_len; t += 2u) {
            HVX_Vector kp = *(const HVX_UVector *)(k_data + (size_t)t * 64u);
            int32_t da, db;
            hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(qv, kp), &da, &db);
            float sa = (float)da * (qe * k_scales[t]);
            float sb = (float)db * (qe * k_scales[t + 1u]);
            scores[t] = sa; scores[t + 1u] = sb;
            if (sa > max_s) max_s = sa;
            if (sb > max_s) max_s = sb;
        }
        if (t < seq_len) {
            int8_t ktmp[128] __attribute__((aligned(128)));
            memcpy(ktmp, k_data + (size_t)t * 64u, 64u);
            memset(ktmp + 64u, 0, 64u);
            int32_t da, d_unused;
            hvx_hsum_i32_halves(Q6_Vw_vrmpy_VbVb(qv, *(const HVX_Vector *)ktmp), &da, &d_unused);
            float sa = (float)da * (qe * k_scales[t]);
            scores[t] = sa;
            if (sa > max_s) max_s = sa;
        }

        hex_l2fetch_bytes(v_data, (size_t)seq_len * 64u);
        hvx_softmax_mul_scales_f32(scores, v_scales, seq_len, max_s);

        HVX_Vector a0 = Q6_V_vzero(), a1 = Q6_V_vzero();
        uint32_t ti = 0;
        for (; ti + 1u < seq_len; ti += 2u) {
            HVX_Vector v_pair = *(const HVX_UVector *)(v_data + (size_t)ti * 64u);
            HVX_VectorPair vh  = Q6_Wh_vunpack_Vb(v_pair);
            HVX_VectorPair vwa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vh));
            HVX_VectorPair vwb = Q6_Ww_vunpack_Vh(Q6_V_hi_W(vh));
            HVX_Vector wa = vsplat_f32(scores[ti]), wb = vsplat_f32(scores[ti + 1u]);
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vadd_Vqf32Vqf32(
                     Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vwa)), wa),
                     Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vwb)), wb)));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vadd_Vqf32Vqf32(
                     Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vwa)), wa),
                     Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vwb)), wb)));
        }
        if (ti < seq_len) {
            int8_t vtmp[128] __attribute__((aligned(128)));
            memcpy(vtmp, v_data + (size_t)ti * 64u, 64u);
            memset(vtmp + 64u, 0, 64u);
            HVX_VectorPair vh  = Q6_Wh_vunpack_Vb(*(const HVX_Vector *)vtmp);
            HVX_VectorPair vwa = Q6_Ww_vunpack_Vh(Q6_V_lo_W(vh));
            HVX_Vector wa = vsplat_f32(scores[ti]);
            a0 = Q6_Vqf32_vadd_Vqf32Vqf32(a0, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_lo_W(vwa)), wa));
            a1 = Q6_Vqf32_vadd_Vqf32Vqf32(a1, Q6_Vqf32_vmpy_VsfVsf(Q6_Vsf_equals_Vw(Q6_V_hi_W(vwa)), wa));
        }
        HVX_Vector *vo = (HVX_Vector *)(j->attn_out + (size_t)h * 64u);
        vo[0] = Q6_Vsf_equals_Vqf32(a0);
        vo[1] = Q6_Vsf_equals_Vqf32(a1);
        return;
    }

    /* Generic head_dim (e.g. 192, 256; multiple of 64) */
    int8_t q_buf[256] __attribute__((aligned(128)));
    const float *qh = j->q + (size_t)h * hd;
    float qam = hvx_absmax_f32(qh, hd);
    float qs   = (qam > 1e-8f) ? (qam * (1.0f / 127.0f)) : 0.0f;
    float qinv = (qam > 1e-8f) ? (127.0f / qam) : 0.0f;
    for (uint32_t d = 0; d < hd; d++) {
        float f = qh[d] * qinv;
        if (f > 127.0f) f = 127.0f; else if (f < -127.0f) f = -127.0f;
        q_buf[d] = (int8_t)((f >= 0.0f) ? (int32_t)(f + 0.5f) : (int32_t)(f - 0.5f));
    }
    const float qe = qs * j->scale;
    float max_s = -1e30f;
    for (uint32_t t = 0; t < seq_len; t++) {
        const int8_t *kt = k_data + (size_t)t * hd;
        HVX_Vector acc = Q6_V_vzero();
        uint32_t d = 0;
        for (; d + 127u < hd; d += 128u) {
            acc = Q6_Vw_vrmpyacc_VwVbVb(acc, *(const HVX_Vector *)(q_buf + d), *(const HVX_UVector *)(kt + d));
        }
        int32_t dot = hvx_hsum_i32(acc);
        for (; d < hd; d++) dot += (int32_t)q_buf[d] * (int32_t)kt[d];
        float s = (float)dot * (qe * k_scales[t]);
        scores[t] = s;
        if (s > max_s) max_s = s;
    }
    hvx_softmax_mul_scales_f32(scores, v_scales, seq_len, max_s);
    float *oh = j->attn_out + (size_t)h * hd;
    memset(oh, 0, (size_t)hd * sizeof(float));
    for (uint32_t ti = 0; ti < seq_len; ti++) {
        float w = scores[ti];
        if (w == 0.0f) continue;
        const int8_t *vt = v_data + (size_t)ti * hd;
        for (uint32_t d = 0; d < hd; d++) oh[d] += w * (float)vt[d];
    }
}

static void hvx_gqa_attn_q8_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    const gqa_attn_q8_job_t *j = (const gqa_attn_q8_job_t *)arg;
    const uint32_t gqa_ratio = j->n_heads / j->n_kv_heads;
    const uint32_t s_stride  = (j->max_seq + 63u) & ~63u;
    float *scores_4 = j->scores_base + (size_t)tid * 4u * s_stride;

    const uint32_t full_kv = (j->n_kv_heads / n_threads) * n_threads;
    for (uint32_t kv_h = tid; kv_h < full_kv; kv_h += n_threads) {
        uint32_t h0 = kv_h * gqa_ratio;
        uint32_t h_end = h0 + gqa_ratio;
        uint32_t h = h0;
        if (j->head_dim == 128u) {
            for (; h + 3u < h_end; h += 4u) {
                hvx_gqa_attn_q8_4q_hd128(j, kv_h, h, scores_4);
            }
        } else if (j->head_dim == 64u) {
            for (; h + 3u < h_end; h += 4u) {
                hvx_gqa_attn_q8_4q_hd64(j, kv_h, h, scores_4);
            }
        }
        for (; h < h_end; h++) {
            hvx_gqa_attn_q8_single_q(j, h, kv_h, scores_4);
        }
    }

    const uint32_t rem_h0 = full_kv * gqa_ratio;
    for (uint32_t h = rem_h0 + tid; h < j->n_heads; h += n_threads) {
        hvx_gqa_attn_q8_single_q(j, h, h / gqa_ratio, scores_4);
    }
}

__attribute__((noinline))
static void hvx_gqa_attn_batch_q8_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    gqa_attn_batch_job_t *bj = (gqa_attn_batch_job_t *)arg;
    const uint32_t gqa_ratio = bj->n_heads / bj->n_kv_heads;
    const uint32_t q_dim     = bj->n_heads * bj->head_dim;
    const uint32_t kv_dim    = bj->n_kv_heads * bj->head_dim;

    /* 1. 4-thread parallel optional QK-Norm + RoPE + Q8_0 KV-cache store across M tokens */
    uint64_t tr0 = (tid == 0) ? qtimer_us() : 0;
    for (uint32_t m = tid; m < bj->M; m += n_threads) {
        float *qm = bj->q_base + (size_t)m * q_dim;
        float *km = bj->k_base + (size_t)m * kv_dim;
        const float *vm = bj->v_base + (size_t)m * kv_dim;
        if (bj->q_norm && bj->k_norm) {
            for (uint32_t h = 0; h < bj->n_heads; h++) {
                hvx_rmsnorm_f32(qm + (size_t)h * bj->head_dim, bj->q_norm,
                                qm + (size_t)h * bj->head_dim, bj->head_dim, bj->rms_norm_eps);
            }
            for (uint32_t h = 0; h < bj->n_kv_heads; h++) {
                hvx_rmsnorm_f32(km + (size_t)h * bj->head_dim, bj->k_norm,
                                km + (size_t)h * bj->head_dim, bj->head_dim, bj->rms_norm_eps);
            }
        }
        uint32_t pos = bj->start_pos + m;
        const float *rp = bj->rope_cos_sin + (size_t)pos * bj->head_dim;
        hvx_rope_heads_f32(qm, rp, bj->n_heads,    bj->head_dim, bj->rope_neox);
        hvx_rope_heads_f32(km, rp, bj->n_kv_heads, bj->head_dim, bj->rope_neox);
        hvx_store_kv_q8(km, vm, (uint8_t *)bj->k_cache, (uint8_t *)bj->v_cache,
                        pos, bj->max_seq, bj->n_kv_heads, bj->head_dim);
    }
    inline_barrier_wait(&bj->bar, n_threads);
    if (tid == 0) bj->rope_us = qtimer_us() - tr0;

    /* 2. Batched causal Q8_0 GQA Attention */
    const uint32_t s_stride = (bj->max_seq + 63u) & ~63u;
    float *scores_4 = bj->scores_base + (size_t)tid * 4u * s_stride;

    gqa_attn_q8_job_t j;
    j.ctx         = bj->ctx;
    j.k_cache     = (const uint8_t *)bj->k_cache;
    j.v_cache     = (const uint8_t *)bj->v_cache;
    j.scores_base = bj->scores_base;
    j.n_heads     = bj->n_heads;
    j.n_kv_heads  = bj->n_kv_heads;
    j.head_dim    = bj->head_dim;
    j.max_seq     = bj->max_seq;
    j.scale       = bj->scale;

    const uint32_t full_kv = (bj->n_kv_heads / n_threads) * n_threads;
    for (uint32_t kv_h = tid; kv_h < full_kv; kv_h += n_threads) {
        uint32_t h0 = kv_h * gqa_ratio;
        uint32_t h_end = h0 + gqa_ratio;
        for (uint32_t m = 0; m < bj->M; m++) {
            j.q        = bj->q_base        + (size_t)m * q_dim;
            j.attn_out = bj->attn_out_base + (size_t)m * q_dim;
            j.seq_len  = bj->start_pos + m + 1u;
            uint32_t h = h0;
            if (bj->head_dim == 128u) {
                for (; h + 3u < h_end; h += 4u) {
                    hvx_gqa_attn_q8_4q_hd128(&j, kv_h, h, scores_4);
                }
            } else if (bj->head_dim == 64u) {
                for (; h + 3u < h_end; h += 4u) {
                    hvx_gqa_attn_q8_4q_hd64(&j, kv_h, h, scores_4);
                }
            }
            for (; h < h_end; h++) {
                hvx_gqa_attn_q8_single_q(&j, h, kv_h, scores_4);
            }
        }
    }

    for (uint32_t kv_h = full_kv; kv_h < bj->n_kv_heads; kv_h++) {
        uint32_t h0 = kv_h * gqa_ratio;
        uint32_t h_end = h0 + gqa_ratio;
        for (uint32_t m = tid; m < bj->M; m += n_threads) {
            j.q        = bj->q_base        + (size_t)m * q_dim;
            j.attn_out = bj->attn_out_base + (size_t)m * q_dim;
            j.seq_len  = bj->start_pos + m + 1u;
            uint32_t h = h0;
            if (bj->head_dim == 128u) {
                for (; h + 3u < h_end; h += 4u) {
                    hvx_gqa_attn_q8_4q_hd128(&j, kv_h, h, scores_4);
                }
            } else if (bj->head_dim == 64u) {
                for (; h + 3u < h_end; h += 4u) {
                    hvx_gqa_attn_q8_4q_hd64(&j, kv_h, h, scores_4);
                }
            }
            for (; h < h_end; h++) {
                hvx_gqa_attn_q8_single_q(&j, h, kv_h, scores_4);
            }
        }
    }
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 6: 4-Thread FFN Activations (ReLU^2-GLU & SwiGLU)
 * ============================================================================ */

typedef struct ffn_act_job {
    float       *gate; /* in-place output: gate[i] = act(gate[i]) * up[i] */
    const float *up;
    uint32_t     dim;
    int          use_relu2;
} ffn_act_job_t;

static void hvx_ffn_act_mul_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    const ffn_act_job_t *j = (const ffn_act_job_t *)arg;
    const uint32_t nvec = j->dim / VLEN_F32;
    const uint32_t vpt  = (nvec + n_threads - 1u) / n_threads;
    const uint32_t v0   = tid * vpt;
    uint32_t v1         = v0 + vpt;
    if (v0 >= nvec) return;
    if (v1 > nvec) v1 = nvec;

    HVX_Vector       *vg = (HVX_Vector *)j->gate;
    const HVX_Vector *vu = (const HVX_Vector *)j->up;

    if (j->use_relu2) {
        const HVX_Vector vzero = Q6_V_vzero();
        for (uint32_t i = v0; i < v1; i++) {
            HVX_Vector g  = Q6_Vsf_vmax_VsfVsf(vg[i], vzero);
            HVX_Vector g2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g, g));
            vg[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g2, vu[i]));
        }
    } else {
        /* SwiGLU: (g / (1 + exp(-g))) * up */
        const HVX_Vector v_neg0 = Q6_V_vsplat_R((int32_t)0x80000000u);
        const HVX_Vector v_one  = vsplat_f32(1.0f);
        for (uint32_t i = v0; i < v1; i++) {
            HVX_Vector g     = vg[i];
            HVX_Vector neg_g = Q6_V_vxor_VV(g, v_neg0);
            HVX_Vector e     = hvx_exp_f32(neg_g);
            HVX_Vector denom = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(v_one, e));
            HVX_Vector sig   = hvx_rcp_pos_f32(denom);
            HVX_Vector silu  = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(g, sig));
            vg[i] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(silu, vu[i]));
        }
    }
}

/* ============================================================================
 * Bare-Metal HVX 128B Kernel 7: 4-Thread Q8_0 vrmpy GEMV (for sharded lm_head)
 *   Weight layout: [N/32, K/4, 128] int8_t -> 32 rows x 4 cols per 128B HVX vector
 * ============================================================================ */

typedef struct q8_gemv_job {
    hexrt_llm_ctx_t *ctx;
    const int8_t    *W_q8;
    const float     *row_scales;
    const int8_t    *act_i8;
    float           *y_out;
    uint32_t         N;           /* Multiple of 128 */
    uint32_t         K;           /* Multiple of 4 */
    uint32_t         row_base;    /* Global vocab row offset for argmax */
    float            act_scale;
    float            t_max[MAX_WORKERS];
    int32_t          t_argmax[MAX_WORKERS];
} q8_gemv_job_t;

static void hvx_q8_gemv_f32_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    q8_gemv_job_t *j = (q8_gemv_job_t *)arg;
    const uint32_t n_groups = j->N / 128u; /* Each group = 4 blocks of 32 rows = 128 rows */
    const uint32_t gpt      = (n_groups + n_threads - 1u) / n_threads;
    const uint32_t g0       = tid * gpt;
    uint32_t g1             = g0 + gpt;
    if (g0 >= n_groups) {
        j->t_max[tid]    = -1e30f;
        j->t_argmax[tid] = -1;
        return;
    }
    if (g1 > n_groups) g1 = n_groups;

    const uint32_t K4        = j->K / 4u;
    const size_t   blk_vecs  = K4;
    const size_t   grp_bytes = 4u * blk_vecs * 128u;
    const int32_t *act32     = (const int32_t *)j->act_i8;
    const HVX_Vector *W_v    = (const HVX_Vector *)j->W_q8;
    const HVX_Vector v_acts  = vsplat_f32(j->act_scale);

    const int use_dma = (j->ctx && j->ctx->dma_slot_bytes >= grp_bytes && tid < MAX_WORKERS);
    uint8_t *dbuf[2] = { NULL, NULL };
    hex_dma_desc_1d_t *ddesc[2] = { NULL, NULL };
    if (use_dma) {
        dbuf[0]  = j->ctx->dma_buf[tid][0];  dbuf[1]  = j->ctx->dma_buf[tid][1];
        ddesc[0] = j->ctx->dma_desc[tid][0]; ddesc[1] = j->ctx->dma_desc[tid][1];
        hex_dmstart(ddesc[0], dbuf[0], W_v + (size_t)(g0 * 4u) * blk_vecs, (uint32_t)grp_bytes);
        hex_dmwait();
    }

    float   best_v = -1e30f;
    int32_t best_i = -1;
    uint32_t slot = 0;

    for (uint32_t g = g0; g < g1; g++) {
        const HVX_Vector *w0, *w1, *w2, *w3;
        if (use_dma) {
            if (g + 1 < g1) {
                hex_dmstart(ddesc[slot ^ 1], dbuf[slot ^ 1],
                            W_v + (size_t)((g + 1) * 4u) * blk_vecs, (uint32_t)grp_bytes);
            }
            const HVX_Vector *base_v = (const HVX_Vector *)dbuf[slot];
            w0 = base_v + 0u * blk_vecs;
            w1 = base_v + 1u * blk_vecs;
            w2 = base_v + 2u * blk_vecs;
            w3 = base_v + 3u * blk_vecs;
        } else {
            const uint32_t nb0 = g * 4u;
            w0 = W_v + (size_t)(nb0 + 0) * blk_vecs;
            w1 = W_v + (size_t)(nb0 + 1) * blk_vecs;
            w2 = W_v + (size_t)(nb0 + 2) * blk_vecs;
            w3 = W_v + (size_t)(nb0 + 3) * blk_vecs;
            if (g + 1 < g1) {
                size_t pf = grp_bytes > 65536u ? 65536u : grp_bytes;
                hex_l2fetch_bytes(W_v + (size_t)((g + 1) * 4u) * blk_vecs, pf);
            }
        }

        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        HVX_Vector acc2 = Q6_V_vzero();
        HVX_Vector acc3 = Q6_V_vzero();

        for (uint32_t kg = 0; kg < K4; kg++) {
            HVX_Vector va = Q6_V_vsplat_R(act32[kg]);
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0[kg], va);
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w1[kg], va);
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w2[kg], va);
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w3[kg], va);
        }

        const HVX_Vector *vs = (const HVX_Vector *)(j->row_scales + (size_t)g * 128u);
        HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(acc0), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[0], v_acts))));
        HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(acc1), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[1], v_acts))));
        HVX_Vector f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(acc2), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[2], v_acts))));
        HVX_Vector f3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(acc3), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[3], v_acts))));

        HVX_Vector *vd = (HVX_Vector *)(j->y_out + (size_t)g * 128u);
        vd[0] = f0;
        vd[1] = f1;
        vd[2] = f2;
        vd[3] = f3;

        HVX_Vector m = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(f0, f1), Q6_Vsf_vmax_VsfVsf(f2, f3));
        float blk_max = hvx_hmax_f32(m);
        if (blk_max > best_v) {
            const float *p = j->y_out + (size_t)g * 128u;
            for (uint32_t k = 0; k < 128u; k++) {
                if (p[k] > best_v) {
                    best_v = p[k];
                    best_i = (int32_t)(j->row_base + g * 128u + k);
                }
            }
        }

        if (use_dma && (g + 1 < g1)) {
            hex_dmwait();
            slot ^= 1u;
        }
    }

    j->t_max[tid]    = best_v;
    j->t_argmax[tid] = best_i;
}

/* Merged multi-shard Q8_0 lm_head worker: 1 single barrier across all vocab shards,
 * seamless DMA across shard boundaries, and parallel per-thread cache clean! */
typedef struct q8_lmhead_job {
    hexrt_llm_ctx_t *ctx;
    const int8_t    *act_i8;
    float            act_scale;
    float            t_max[MAX_WORKERS];
    int32_t          t_argmax[MAX_WORKERS];
} q8_lmhead_job_t;

static void hvx_q8_lmhead_multi_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    q8_lmhead_job_t *j = (q8_lmhead_job_t *)arg;
    hexrt_llm_ctx_t *ctx = j->ctx;
    const hexrt_llm_model_cfg_t *c = &ctx->cfg;
    const uint32_t n_shards = c->n_lmhead_shards;

    uint32_t shard_g0[HEXRT_LLM_MAX_EMBD_SHARDS];
    uint32_t shard_ng[HEXRT_LLM_MAX_EMBD_SHARDS];
    uint32_t total_groups = 0;
    for (uint32_t s = 0; s < n_shards; s++) {
        shard_g0[s] = total_groups;
        shard_ng[s] = c->lmhead_shard_rows[s] / 128u;
        total_groups += shard_ng[s];
    }

    const uint32_t base = total_groups / n_threads;
    const uint32_t rem  = total_groups % n_threads;
    const uint32_t g_start = tid * base + (tid < rem ? tid : rem);
    const uint32_t g_end   = g_start + base + (tid < rem ? 1u : 0u);
    if (g_start >= g_end) {
        j->t_max[tid]    = -1e30f;
        j->t_argmax[tid] = -1;
        return;
    }

    const uint32_t K4        = c->d_model / 4u;
    const size_t   blk_vecs  = K4;
    const size_t   grp_bytes = 4u * blk_vecs * 128u;
    const int32_t *act32     = (const int32_t *)j->act_i8;
    const HVX_Vector v_acts  = vsplat_f32(j->act_scale);

    /* Find starting shard for g_start */
    uint32_t cur_s = 0;
    while (cur_s + 1u < n_shards && g_start >= shard_g0[cur_s] + shard_ng[cur_s]) cur_s++;

    const int use_dma = (ctx->dma_slot_bytes >= grp_bytes && tid < MAX_WORKERS);
    uint8_t *dbuf[2] = { NULL, NULL };
    hex_dma_desc_1d_t *ddesc[2] = { NULL, NULL };
    if (use_dma) {
        dbuf[0]  = ctx->dma_buf[tid][0];  dbuf[1]  = ctx->dma_buf[tid][1];
        ddesc[0] = ctx->dma_desc[tid][0]; ddesc[1] = ctx->dma_desc[tid][1];
        uint32_t loc_g = g_start - shard_g0[cur_s];
        const HVX_Vector *W0 = (const HVX_Vector *)ctx->lm_head_ptr[cur_s];
        hex_dmstart(ddesc[0], dbuf[0], W0 + (size_t)(loc_g * 4u) * blk_vecs, (uint32_t)grp_bytes);
        hex_dmwait();
    }

    float   best_v = -1e30f;
    int32_t best_i = -1;
    uint32_t slot  = 0;

    for (uint32_t g = g_start; g < g_end; g++) {
        while (cur_s + 1u < n_shards && g >= shard_g0[cur_s] + shard_ng[cur_s]) cur_s++;
        const uint32_t loc_g = g - shard_g0[cur_s];

        const HVX_Vector *w0, *w1, *w2, *w3;
        if (use_dma) {
            if (g + 1u < g_end) {
                uint32_t next_g = g + 1u;
                uint32_t next_s = cur_s;
                while (next_s + 1u < n_shards && next_g >= shard_g0[next_s] + shard_ng[next_s]) next_s++;
                uint32_t next_loc = next_g - shard_g0[next_s];
                const HVX_Vector *Wn = (const HVX_Vector *)ctx->lm_head_ptr[next_s];
                hex_dmstart(ddesc[slot ^ 1], dbuf[slot ^ 1],
                            Wn + (size_t)(next_loc * 4u) * blk_vecs, (uint32_t)grp_bytes);
            }
            const HVX_Vector *base_v = (const HVX_Vector *)dbuf[slot];
            w0 = base_v + 0u * blk_vecs;
            w1 = base_v + 1u * blk_vecs;
            w2 = base_v + 2u * blk_vecs;
            w3 = base_v + 3u * blk_vecs;
        } else {
            const HVX_Vector *Ws = (const HVX_Vector *)ctx->lm_head_ptr[cur_s];
            const uint32_t nb0 = loc_g * 4u;
            w0 = Ws + (size_t)(nb0 + 0) * blk_vecs;
            w1 = Ws + (size_t)(nb0 + 1) * blk_vecs;
            w2 = Ws + (size_t)(nb0 + 2) * blk_vecs;
            w3 = Ws + (size_t)(nb0 + 3) * blk_vecs;
        }

        HVX_Vector acc0 = Q6_V_vzero();
        HVX_Vector acc1 = Q6_V_vzero();
        HVX_Vector acc2 = Q6_V_vzero();
        HVX_Vector acc3 = Q6_V_vzero();

        for (uint32_t kg = 0; kg < K4; kg++) {
            HVX_Vector va = Q6_V_vsplat_R(act32[kg]);
            acc0 = Q6_Vw_vrmpyacc_VwVbVb(acc0, w0[kg], va);
            acc1 = Q6_Vw_vrmpyacc_VwVbVb(acc1, w1[kg], va);
            acc2 = Q6_Vw_vrmpyacc_VwVbVb(acc2, w2[kg], va);
            acc3 = Q6_Vw_vrmpyacc_VwVbVb(acc3, w3[kg], va);
        }

        const HVX_Vector *vs = (const HVX_Vector *)(ctx->lm_head_s_ptr[cur_s] + (size_t)loc_g * 128u);
        HVX_Vector f0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(acc0), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[0], v_acts))));
        HVX_Vector f1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(acc1), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[1], v_acts))));
        HVX_Vector f2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(acc2), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[2], v_acts))));
        HVX_Vector f3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(
            Q6_Vsf_equals_Vw(acc3), Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vs[3], v_acts))));

        float *out_p = ctx->logits_out + (size_t)g * 128u;
        HVX_Vector *vd = (HVX_Vector *)out_p;
        vd[0] = f0;
        vd[1] = f1;
        vd[2] = f2;
        vd[3] = f3;

        HVX_Vector m = Q6_Vsf_vmax_VsfVsf(Q6_Vsf_vmax_VsfVsf(f0, f1), Q6_Vsf_vmax_VsfVsf(f2, f3));
        float blk_max = hvx_hmax_f32(m);
        if (blk_max > best_v) {
            for (uint32_t k = 0; k < 128u; k++) {
                if (out_p[k] > best_v) {
                    best_v = out_p[k];
                    best_i = (int32_t)(g * 128u + k);
                }
            }
        }

        /* Clean the 8 hot cache lines (512B) right after writing, overlapping with next DMA! */
        uint8_t *cp = (uint8_t *)out_p;
        for (uint32_t off = 0; off < 512u; off += 64u) {
            Q6_dccleaninva_A(cp + off);
        }

        if (use_dma && (g + 1u < g_end)) {
            hex_dmwait();
            slot ^= 1u;
        }
    }

    asm volatile(" syncht\n" : : : "memory");
    j->t_max[tid]    = best_v;
    j->t_argmax[tid] = best_i;
}

/* ============================================================================
 * Embedding Lookup (from sharded Q8_0 coalesced OR row-major FP16)
 * ============================================================================ */

static void embd_lookup_f32(const hexrt_llm_ctx_t *ctx, int32_t tok_id, float *dst_x) {
    const uint32_t d_model = ctx->cfg.d_model;
    if (tok_id < 0 || (uint32_t)tok_id >= ctx->cfg.vocab_size) {
        memset(dst_x, 0, (size_t)d_model * sizeof(float));
        return;
    }

    uint32_t row = (uint32_t)tok_id;
    uint32_t shard = 0;
    while (shard + 1 < ctx->cfg.n_embd_shards && row >= ctx->cfg.embd_shard_rows[shard]) {
        row -= ctx->cfg.embd_shard_rows[shard];
        shard++;
    }

    if (ctx->cfg.flags & HEXRT_LLM_FLAG_EMBD_F16) {
        const uint16_t *src = ((const uint16_t *)ctx->tok_embd_ptr[shard]) + (size_t)row * d_model;
        hex_l2fetch_bytes(src, (size_t)d_model * 2u);
        for (uint32_t i = 0; i < d_model; i++) {
            dst_x[i] = fast_f16_to_f32(src[i]);
        }
    } else {
        /* Sharded Q8_0 coalesced layout: [shard_rows/32, d_model/4, 128] int8_t */
        const uint32_t nb   = row / 32u;
        const uint32_t lane = row % 32u;
        const uint32_t K4   = d_model / 4u;
        const int8_t *base  = ((const int8_t *)ctx->tok_embd_ptr[shard]) + (size_t)nb * K4 * 128u + lane * 4u;
        const float   scale = ctx->tok_embd_s_ptr[shard][row];
        for (uint32_t kg = 0; kg < K4; kg++) {
            const int8_t *q4 = base + (size_t)kg * 128u;
            dst_x[4 * kg + 0] = (float)q4[0] * scale;
            dst_x[4 * kg + 1] = (float)q4[1] * scale;
            dst_x[4 * kg + 2] = (float)q4[2] * scale;
            dst_x[4 * kg + 3] = (float)q4[3] * scale;
        }
    }
}

typedef struct embd_batch_job {
    const hexrt_llm_ctx_t *ctx;
    const int32_t         *toks;
    float                 *dst_x;
    uint32_t               M;
} embd_batch_job_t;

static void embd_batch_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    const embd_batch_job_t *j = (const embd_batch_job_t *)arg;
    const uint32_t d_model = j->ctx->cfg.d_model;
    for (uint32_t m = tid; m < j->M; m += n_threads) {
        embd_lookup_f32(j->ctx, j->toks[m], j->dst_x + (size_t)m * d_model);
    }
}

/* ============================================================================
 * 1-Kick Full-Model Single-Token Forward Step (Runs Entirely on Hexagon v73!)
 * ============================================================================ */

__attribute__((noinline))
static void forward_one_token(
    hexrt_llm_ctx_t       *ctx,
    int32_t                tok_id,
    uint32_t               pos,
    uint32_t               n_threads,
    int                    do_logits,
    uint32_t               stop_after_layer,
    hexrt_llm_fwd_stats_t *st)
{
    const hexrt_llm_model_cfg_t *c = &ctx->cfg;
    const uint32_t q_dim  = c->n_heads * c->head_dim;
    const uint32_t kv_dim = c->n_kv_heads * c->head_dim;
    const int has_subln   = (c->flags & HEXRT_LLM_FLAG_HAS_SUB_NORM) != 0;
    const int use_relu2   = (c->flags & HEXRT_LLM_FLAG_ACT_RELU2)    != 0;
    const int rope_neox   = (c->flags & HEXRT_LLM_FLAG_ROPE_NEOX)    != 0;
    const int has_qk_norm = (c->flags & HEXRT_LLM_FLAG_HAS_QK_NORM)  != 0;
    const int is_q4       = (c->flags & HEXRT_LLM_FLAG_WEIGHTS_Q4_0) != 0;
    const int is_kv_q8    = (c->flags & HEXRT_LLM_FLAG_KV_Q8_0)      != 0;
    const uint32_t n_run_layers = (stop_after_layer > 0 && stop_after_layer < c->n_layers)
                                  ? stop_after_layer : c->n_layers;

    uint64_t t0, t1;

    /* 1. Token Embedding Lookup -> ctx->x in VTCM */
    t0 = qtimer_us();
    embd_lookup_f32(ctx, tok_id, ctx->x);
    st->t_embd_us += qtimer_us() - t0;

    const float *rope_pos = ctx->rope_cos_sin + (size_t)pos * c->head_dim;
    const float attn_scale = fast_rsqrtf((float)c->head_dim);

    /* 2. Transformer Decoder Layers */
    for (uint32_t il = 0; il < n_run_layers; il++) {
        const resolved_layer_t *L = &ctx->layers[il];

        /* 2a. Pre-Attention RMSNorm -> x_norm */
        t0 = qtimer_us();
        float max_a = hvx_rmsnorm_f32(ctx->x, L->attn_norm, ctx->x_norm, c->d_model, c->rms_norm_eps);
        t1 = qtimer_us();
        st->t_norm_us += (t1 - t0);

        /* 2b+2c. Fused Quant + Q+K+V GEMV (native Q4_0 or 2-bit vlut16) */
        t0 = qtimer_us();
        if (is_q4) {
            fused_q4_gemv_job_t qj;
            qj.ctx = ctx; qj.x_f32 = ctx->x_norm;
            qj.act_i8 = ctx->act_i8; qj.act_scales = ctx->q4_act_scales; qj.neg8_sum = ctx->q4_neg8_sum;
            qj.n_projs = 3;
            qj.W[0] = L->wq; qj.bias[0] = L->bq; qj.y_out[0] = ctx->q; qj.n_blocks[0] = q_dim  / VLEN;
            qj.W[1] = L->wk; qj.bias[1] = L->bk; qj.y_out[1] = ctx->k; qj.n_blocks[1] = kv_dim / VLEN;
            qj.W[2] = L->wv; qj.bias[2] = L->bv; qj.y_out[2] = ctx->v; qj.n_blocks[2] = kv_dim / VLEN;
            qj.K = c->d_model; qj.add_residual = 0; qj.quant_us = 0;
            inline_barrier_init(&qj.bar);
            llm_pool_run(&ctx->pool, hvx_fused_q4_gemv_worker, &qj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_lut_us  += qj.quant_us;
            st->t_gemv_us += (dt > qj.quant_us) ? (dt - qj.quant_us) : 0;
        } else {
            float gamma = (max_a > 1e-5f) ? max_a : 1e-5f;
            fused_lut_gemv_job_t fj;
            fj.ctx = ctx; fj.x_f32 = ctx->x_norm; fj.vtcm_luts = ctx->vtcm_luts;
            fj.n_projs = 3;
            fj.W[0] = L->wq; fj.row_scales[0] = L->sq; fj.bias[0] = L->bq; fj.y_out[0] = ctx->q; fj.n_blocks[0] = q_dim  / VLEN;
            fj.W[1] = L->wk; fj.row_scales[1] = L->sk; fj.bias[1] = L->bk; fj.y_out[1] = ctx->k; fj.n_blocks[1] = kv_dim / VLEN;
            fj.W[2] = L->wv; fj.row_scales[2] = L->sv; fj.bias[2] = L->bv; fj.y_out[2] = ctx->v; fj.n_blocks[2] = kv_dim / VLEN;
            fj.K = c->d_model; fj.inv_s = 127.0f / gamma; fj.act_scale = gamma / 127.0f; fj.add_residual = 0;
            fj.lut_us = 0;
            inline_barrier_init(&fj.bar);
            llm_pool_run(&ctx->pool, hvx_fused_lut_gemv_worker, &fj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_lut_us  += fj.lut_us;
            st->t_gemv_us += (dt > fj.lut_us) ? (dt - fj.lut_us) : 0;
        }

        /* Optional per-head QK-Norm (Qwen3) */
        if (has_qk_norm && L->q_norm && L->k_norm) {
            t0 = qtimer_us();
            for (uint32_t h = 0; h < c->n_heads; h++) {
                hvx_rmsnorm_f32(ctx->q + (size_t)h * c->head_dim, L->q_norm,
                                ctx->q + (size_t)h * c->head_dim, c->head_dim, c->rms_norm_eps);
            }
            for (uint32_t h = 0; h < c->n_kv_heads; h++) {
                hvx_rmsnorm_f32(ctx->k + (size_t)h * c->head_dim, L->k_norm,
                                ctx->k + (size_t)h * c->head_dim, c->head_dim, c->rms_norm_eps);
            }
            st->t_norm_us += qtimer_us() - t0;
        }

        /* 2d. HVX RoPE on Q and K + store K, V into contiguous per-KV-head FP16 or Q8_0 KV cache */
        t0 = qtimer_us();
        hvx_rope_heads_f32(ctx->q, rope_pos, c->n_heads,    c->head_dim, rope_neox);
        hvx_rope_heads_f32(ctx->k, rope_pos, c->n_kv_heads, c->head_dim, rope_neox);
        if (is_kv_q8) {
            hvx_store_kv_q8(ctx->k, ctx->v, (uint8_t *)L->k_cache, (uint8_t *)L->v_cache,
                            pos, c->max_seq, c->n_kv_heads, c->head_dim);
        } else {
            hvx_store_kv_f16(ctx->k, ctx->v, L->k_cache, L->v_cache,
                             pos, c->max_seq, c->n_kv_heads, c->head_dim);
        }
        st->t_rope_us += qtimer_us() - t0;

        /* 2e. 4-Thread HVX GQA Attention over persistent FP16 or Q8_0 KV cache */
        t0 = qtimer_us();
        if (is_kv_q8) {
            gqa_attn_q8_job_t aj = {
                ctx, ctx->q, (const uint8_t *)L->k_cache, (const uint8_t *)L->v_cache,
                ctx->attn_out, ctx->attn_scores,
                c->n_heads, c->n_kv_heads, c->head_dim, pos + 1u, c->max_seq, attn_scale
            };
            llm_pool_run(&ctx->pool, hvx_gqa_attn_q8_worker, &aj, n_threads);
        } else {
            gqa_attn_job_t aj = {
                ctx, ctx->q, L->k_cache, L->v_cache, ctx->attn_out, ctx->attn_scores, ctx->attn_probs16,
                c->n_heads, c->n_kv_heads, c->head_dim, pos + 1u, c->max_seq, attn_scale
            };
            llm_pool_run(&ctx->pool, hvx_gqa_attn_worker, &aj, n_threads);
        }
        st->t_attn_us += qtimer_us() - t0;

        /* 2f+2g. Optional BitNet attn_sub_norm + Fused LUT + O projection + Residual Add */
        float o_max = -1.0f;
        const float *o_in = ctx->attn_out;
        if (has_subln && L->attn_sub_norm) {
            t0 = qtimer_us();
            o_max = hvx_rmsnorm_f32(ctx->attn_out, L->attn_sub_norm, ctx->x_norm, q_dim, c->rms_norm_eps);
            st->t_norm_us += qtimer_us() - t0;
            o_in = ctx->x_norm;
        }
        t0 = qtimer_us();
        if (is_q4) {
            fused_q4_gemv_job_t qj;
            qj.ctx = ctx; qj.x_f32 = o_in;
            qj.act_i8 = ctx->act_i8; qj.act_scales = ctx->q4_act_scales; qj.neg8_sum = ctx->q4_neg8_sum;
            qj.n_projs = 1;
            qj.W[0] = L->wo; qj.bias[0] = NULL; qj.y_out[0] = ctx->x; qj.n_blocks[0] = c->d_model / VLEN;
            qj.K = q_dim; qj.add_residual = 1; qj.quant_us = 0;
            inline_barrier_init(&qj.bar);
            llm_pool_run(&ctx->pool, hvx_fused_q4_gemv_worker, &qj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_lut_us  += qj.quant_us;
            st->t_gemv_us += (dt > qj.quant_us) ? (dt - qj.quant_us) : 0;
        } else {
            float om = (o_max >= 0.0f) ? o_max : hvx_absmax_f32(o_in, q_dim);
            float gamma = (om > 1e-5f) ? om : 1e-5f;
            fused_lut_gemv_job_t fj;
            fj.ctx = ctx; fj.x_f32 = o_in; fj.vtcm_luts = ctx->vtcm_luts;
            fj.n_projs = 1;
            fj.W[0] = L->wo; fj.row_scales[0] = L->so; fj.bias[0] = NULL; fj.y_out[0] = ctx->x; fj.n_blocks[0] = c->d_model / VLEN;
            fj.K = q_dim; fj.inv_s = 127.0f / gamma; fj.act_scale = gamma / 127.0f; fj.add_residual = 1;
            fj.lut_us = 0;
            inline_barrier_init(&fj.bar);
            llm_pool_run(&ctx->pool, hvx_fused_lut_gemv_worker, &fj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_lut_us  += fj.lut_us;
            st->t_gemv_us += (dt > fj.lut_us) ? (dt - fj.lut_us) : 0;
        }

        /* 2h. Pre-FFN RMSNorm -> x_norm */
        t0 = qtimer_us();
        max_a = hvx_rmsnorm_f32(ctx->x, L->ffn_norm, ctx->x_norm, c->d_model, c->rms_norm_eps);
        st->t_norm_us += qtimer_us() - t0;

        /* 2i+2j. Fused Quant + Gate+Up GEMV (native Q4_0 or 2-bit vlut16) */
        t0 = qtimer_us();
        if (is_q4) {
            fused_q4_gemv_job_t qj;
            qj.ctx = ctx; qj.x_f32 = ctx->x_norm;
            qj.act_i8 = ctx->act_i8; qj.act_scales = ctx->q4_act_scales; qj.neg8_sum = ctx->q4_neg8_sum;
            qj.n_projs = 2;
            qj.W[0] = L->wgate; qj.bias[0] = NULL; qj.y_out[0] = ctx->gate; qj.n_blocks[0] = c->d_ff / VLEN;
            qj.W[1] = L->wup;   qj.bias[1] = NULL; qj.y_out[1] = ctx->up;   qj.n_blocks[1] = c->d_ff / VLEN;
            qj.K = c->d_model; qj.add_residual = 0; qj.quant_us = 0;
            inline_barrier_init(&qj.bar);
            llm_pool_run(&ctx->pool, hvx_fused_q4_gemv_worker, &qj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_lut_us  += qj.quant_us;
            st->t_gemv_us += (dt > qj.quant_us) ? (dt - qj.quant_us) : 0;
        } else {
            float gamma = (max_a > 1e-5f) ? max_a : 1e-5f;
            fused_lut_gemv_job_t fj;
            fj.ctx = ctx; fj.x_f32 = ctx->x_norm; fj.vtcm_luts = ctx->vtcm_luts;
            fj.n_projs = 2;
            fj.W[0] = L->wgate; fj.row_scales[0] = L->sgate; fj.bias[0] = NULL; fj.y_out[0] = ctx->gate; fj.n_blocks[0] = c->d_ff / VLEN;
            fj.W[1] = L->wup;   fj.row_scales[1] = L->sup;   fj.bias[1] = NULL; fj.y_out[1] = ctx->up;   fj.n_blocks[1] = c->d_ff / VLEN;
            fj.K = c->d_model; fj.inv_s = 127.0f / gamma; fj.act_scale = gamma / 127.0f; fj.add_residual = 0;
            fj.lut_us = 0;
            inline_barrier_init(&fj.bar);
            llm_pool_run(&ctx->pool, hvx_fused_lut_gemv_worker, &fj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_lut_us  += fj.lut_us;
            st->t_gemv_us += (dt > fj.lut_us) ? (dt - fj.lut_us) : 0;
        }

        /* 2k. 4-Thread HVX ReLU^2(gate)*up or SiLU(gate)*up (in-place into ctx->gate) */
        t0 = qtimer_us();
        ffn_act_job_t fj_act = { ctx->gate, ctx->up, c->d_ff, use_relu2 };
        llm_pool_run(&ctx->pool, hvx_ffn_act_mul_worker, &fj_act, n_threads);
        st->t_ffn_us += qtimer_us() - t0;

        /* 2l+2m. Optional BitNet ffn_sub_norm + Fused LUT + Down projection + Residual Add */
        float d_max = -1.0f;
        const float *d_in = ctx->gate;
        if (has_subln && L->ffn_sub_norm) {
            t0 = qtimer_us();
            d_max = hvx_rmsnorm_f32(ctx->gate, L->ffn_sub_norm, ctx->up, c->d_ff, c->rms_norm_eps);
            st->t_norm_us += qtimer_us() - t0;
            d_in = ctx->up;
        }
        t0 = qtimer_us();
        if (is_q4) {
            fused_q4_gemv_job_t qj;
            qj.ctx = ctx; qj.x_f32 = d_in;
            qj.act_i8 = ctx->act_i8; qj.act_scales = ctx->q4_act_scales; qj.neg8_sum = ctx->q4_neg8_sum;
            qj.n_projs = 1;
            qj.W[0] = L->wdown; qj.bias[0] = NULL; qj.y_out[0] = ctx->x; qj.n_blocks[0] = c->d_model / VLEN;
            qj.K = c->d_ff; qj.add_residual = 1; qj.quant_us = 0;
            inline_barrier_init(&qj.bar);
            llm_pool_run(&ctx->pool, hvx_fused_q4_gemv_worker, &qj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_lut_us  += qj.quant_us;
            st->t_gemv_us += (dt > qj.quant_us) ? (dt - qj.quant_us) : 0;
        } else {
            float dm = (d_max >= 0.0f) ? d_max : hvx_absmax_f32(d_in, c->d_ff);
            float gamma = (dm > 1e-5f) ? dm : 1e-5f;
            fused_lut_gemv_job_t fj;
            fj.ctx = ctx; fj.x_f32 = d_in; fj.vtcm_luts = ctx->vtcm_luts;
            fj.n_projs = 1;
            fj.W[0] = L->wdown; fj.row_scales[0] = L->sdown; fj.bias[0] = NULL; fj.y_out[0] = ctx->x; fj.n_blocks[0] = c->d_model / VLEN;
            fj.K = c->d_ff; fj.inv_s = 127.0f / gamma; fj.act_scale = gamma / 127.0f; fj.add_residual = 1;
            fj.lut_us = 0;
            inline_barrier_init(&fj.bar);
            llm_pool_run(&ctx->pool, hvx_fused_lut_gemv_worker, &fj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_lut_us  += fj.lut_us;
            st->t_gemv_us += (dt > fj.lut_us) ? (dt - fj.lut_us) : 0;
        }
    }

    /* Optional hidden state dump (for layer-by-layer parity verification) */
    if (ctx->hidden_out) {
        memcpy(ctx->hidden_out, ctx->x, (size_t)c->d_model * sizeof(float));
        hex_cache_clean(ctx->hidden_out, (size_t)c->d_model * sizeof(float));
    }

    /* 3. Final RMSNorm + Sharded HVX Q8_0 lm_head GEMV */
    if (do_logits) {
        t0 = qtimer_us();
        float max_f = hvx_rmsnorm_f32(ctx->x, ctx->output_norm, ctx->x_norm, c->d_model, c->rms_norm_eps);
        st->t_norm_us += qtimer_us() - t0;

        t0 = qtimer_us();
        float lm_act_s = hvx_quant_act_i8(ctx->x_norm, ctx->act_i8, c->d_model, max_f);

        q8_lmhead_job_t lmj;
        lmj.ctx       = ctx;
        lmj.act_i8    = ctx->act_i8;
        lmj.act_scale = lm_act_s;
        llm_pool_run(&ctx->pool, hvx_q8_lmhead_multi_worker, &lmj, n_threads);

        float   best_v = -1e30f;
        int32_t best_i = -1;
        for (uint32_t t = 0; t < n_threads; t++) {
            if (lmj.t_argmax[t] >= 0 && lmj.t_max[t] > best_v) {
                best_v = lmj.t_max[t];
                best_i = lmj.t_argmax[t];
            }
        }
        st->t_lmhead_us += qtimer_us() - t0;
        st->argmax_token = best_i;
        st->argmax_logit = best_v;
    }
}

/* ============================================================================
 * Batched Multi-Token Prefill Forward Pass (M = 2..32 tokens per DDR weight load!)
 *   Uses ZERO VTCM LUTs: dual-issue Q6_Vw_vrmpyacc_VwVubRb over unpacked uint8 K-tiles!
 *   Overlays Attention & FFN activations in VTCM, fuses 4-thread RMSNorm+Quant+DMA overlap,
 *   and stays 100% bit-exact with forward_one_token()!
 * ============================================================================ */

static size_t align128(size_t n);

__attribute__((noinline))
static void forward_batch_tokens(
    hexrt_llm_ctx_t       *ctx,
    const int32_t         *toks,
    uint32_t               M,
    uint32_t               start_pos,
    uint32_t               n_threads,
    int                    do_logits_last,
    uint32_t               stop_after_layer,
    hexrt_llm_fwd_stats_t *st)
{
    const hexrt_llm_model_cfg_t *c = &ctx->cfg;
    const uint32_t d_model = c->d_model;
    const uint32_t d_ff    = c->d_ff;
    const uint32_t q_dim   = c->n_heads * c->head_dim;
    const uint32_t kv_dim  = c->n_kv_heads * c->head_dim;
    const int has_subln    = (c->flags & HEXRT_LLM_FLAG_HAS_SUB_NORM) != 0;
    const int use_relu2    = (c->flags & HEXRT_LLM_FLAG_ACT_RELU2)    != 0;
    const int rope_neox    = (c->flags & HEXRT_LLM_FLAG_ROPE_NEOX)    != 0;
    const int has_qk_norm  = (c->flags & HEXRT_LLM_FLAG_HAS_QK_NORM)  != 0;
    const int is_kv_q8     = (c->flags & HEXRT_LLM_FLAG_KV_Q8_0)      != 0;
    const uint32_t n_run_layers = (stop_after_layer > 0 && stop_after_layer < c->n_layers)
                                  ? stop_after_layer : c->n_layers;

    const uint32_t max_dq = (q_dim > d_model) ? q_dim : d_model;

    /* Partition VTCM temporarily for M tokens (overlays Attention & FFN scratch; ZERO LUTs!) */
    const size_t sz_x        = align128((size_t)M * d_model * 4u);
    const size_t sz_xnorm    = align128((size_t)M * max_dq  * 4u);
    const size_t sz_q        = align128((size_t)M * q_dim   * 4u);
    const size_t sz_k        = align128((size_t)M * kv_dim  * 4u);
    const size_t sz_v        = align128((size_t)M * kv_dim  * 4u);
    const size_t sz_aout     = align128((size_t)M * q_dim   * 4u);
    const size_t sz_gate     = align128((size_t)M * d_ff    * 4u);
    const size_t sz_up       = align128((size_t)M * d_ff    * 4u);
    const size_t sz_attn_blk = sz_q + sz_k + sz_v + sz_aout;
    const size_t sz_ffn_blk  = sz_gate + sz_up;
    const size_t sz_work     = (sz_ffn_blk > sz_attn_blk) ? sz_ffn_blk : sz_attn_blk;
    const size_t sz_wtile    = align128((size_t)4u * VRMPY_KTILE_KG * VLEN);
    const size_t sz_acc      = align128((size_t)M * 4u * VLEN);

    uint8_t *vbase = (uint8_t *)ctx->vtcm_ptr;
    size_t off = 0;
    float *b_x     = (float *)(vbase + off); off += sz_x;
    float *b_xnorm = (float *)(vbase + off); off += sz_xnorm;

    /* Attention & FFN share the same VTCM work region (never live simultaneously) */
    uint8_t *work_base = vbase + off; off += sz_work;
    float *b_q    = (float *)(work_base);
    float *b_k    = (float *)(work_base + sz_q);
    float *b_v    = (float *)(work_base + sz_q + sz_k);
    float *b_aout = (float *)(work_base + sz_q + sz_k + sz_v);
    float *b_gate = (float *)(work_base);
    float *b_up   = (float *)(work_base + sz_gate);

    HVX_Vector *b_wtile[MAX_WORKERS];
    HVX_Vector *b_acc[MAX_WORKERS];
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        b_wtile[t] = (HVX_Vector *)(vbase + off); off += sz_wtile;
        b_acc[t]   = (HVX_Vector *)(vbase + off); off += sz_acc;
    }

    uint8_t *b_dma_buf[MAX_WORKERS][2];
    size_t b_dma_slot = 0;
    if (ctx->vtcm_acquired > off + 16384u * MAX_WORKERS * 2u) {
        size_t rem = ctx->vtcm_acquired - off;
        b_dma_slot = (rem / (MAX_WORKERS * 2u)) & ~(size_t)127u;
        for (uint32_t t = 0; t < MAX_WORKERS; t++) {
            for (uint32_t s = 0; s < 2u; s++) {
                b_dma_buf[t][s] = vbase + off;
                off += b_dma_slot;
            }
        }
    } else {
        for (uint32_t t = 0; t < MAX_WORKERS; t++) {
            b_dma_buf[t][0] = b_dma_buf[t][1] = NULL;
        }
    }

    uint64_t t0;

    /* 1. 4-Thread Parallel Token Embedding Lookup for all M tokens */
    t0 = qtimer_us();
    {
        embd_batch_job_t ej = { ctx, toks, b_x, M };
        llm_pool_run(&ctx->pool, embd_batch_worker, &ej, n_threads);
    }
    st->t_embd_us += qtimer_us() - t0;

    const float attn_scale = fast_rsqrtf((float)c->head_dim);

    vrmpy_gemm_batch_job_t bj;
    bj.ctx            = ctx;
    bj.dma_slot_bytes = b_dma_slot;
    bj.rms_norm_eps   = c->rms_norm_eps;
    bj.act_i8         = ctx->act_i8;
    bj.M              = M;
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        bj.dma_buf[t][0] = b_dma_buf[t][0];
        bj.dma_buf[t][1] = b_dma_buf[t][1];
        bj.w_tile[t]     = b_wtile[t];
        bj.acc_buf[t]    = b_acc[t];
    }

    /* 2. Transformer Decoder Layers (each layer's weights read ONCE for all M tokens!) */
    for (uint32_t il = 0; il < n_run_layers; il++) {
        const resolved_layer_t *L = &ctx->layers[il];

        /* 2a+2b+2c. Fused 4-Thread Pre-Attn RMSNorm + INT8 Quant + Q/K/V Dual-Issue vrmpy GEMM */
        t0 = qtimer_us();
        bj.x_in = b_x; bj.x_stride_f32 = d_model;
        bj.norm_w = L->attn_norm; bj.x_norm_out = b_xnorm;
        bj.n_projs = 3;
        bj.W[0] = L->wq; bj.row_scales[0] = L->sq; bj.bias[0] = L->bq; bj.y_out[0] = b_q; bj.y_stride_f32[0] = q_dim;  bj.n_blocks[0] = q_dim  / VLEN;
        bj.W[1] = L->wk; bj.row_scales[1] = L->sk; bj.bias[1] = L->bk; bj.y_out[1] = b_k; bj.y_stride_f32[1] = kv_dim; bj.n_blocks[1] = kv_dim / VLEN;
        bj.W[2] = L->wv; bj.row_scales[2] = L->sv; bj.bias[2] = L->bv; bj.y_out[2] = b_v; bj.y_stride_f32[2] = kv_dim; bj.n_blocks[2] = kv_dim / VLEN;
        bj.K = d_model; bj.add_residual = 0; bj.prep_us = 0;
        inline_barrier_init(&bj.bar);
        llm_pool_run(&ctx->pool, hvx_vrmpy_gemm_batch_worker, &bj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += bj.prep_us;
            st->t_gemv_us += (dt > bj.prep_us) ? (dt - bj.prep_us) : 0;
        }

        /* 2d+2e. Fused 4-Thread (Optional QK-Norm) + RoPE + KV-Store + Causal GQA Attention */
        t0 = qtimer_us();
        {
            gqa_attn_batch_job_t abj;
            abj.ctx          = ctx;
            abj.q_base       = b_q;
            abj.k_base       = b_k;
            abj.v_base       = b_v;
            abj.q_norm       = (has_qk_norm && L->q_norm && L->k_norm) ? L->q_norm : NULL;
            abj.k_norm       = (has_qk_norm && L->q_norm && L->k_norm) ? L->k_norm : NULL;
            abj.rope_cos_sin = ctx->rope_cos_sin;
            abj.k_cache      = L->k_cache;
            abj.v_cache      = L->v_cache;
            abj.attn_out_base= b_aout;
            abj.scores_base  = ctx->attn_scores;
            abj.probs16_base = ctx->attn_probs16;
            abj.n_heads      = c->n_heads;
            abj.n_kv_heads   = c->n_kv_heads;
            abj.head_dim     = c->head_dim;
            abj.start_pos    = start_pos;
            abj.M            = M;
            abj.max_seq      = c->max_seq;
            abj.scale        = attn_scale;
            abj.rms_norm_eps = c->rms_norm_eps;
            abj.rope_neox    = rope_neox;
            abj.rope_us      = 0;
            inline_barrier_init(&abj.bar);
            llm_pool_run(&ctx->pool, is_kv_q8 ? hvx_gqa_attn_batch_q8_worker : hvx_gqa_attn_batch_worker, &abj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_rope_us += abj.rope_us;
            st->t_attn_us += (dt > abj.rope_us) ? (dt - abj.rope_us) : 0;
        }

        /* 2f+2g. Fused 4-Thread (Optional Attn SubLN) + INT8 Quant + O vrmpy GEMM + Residual */
        t0 = qtimer_us();
        bj.x_in = b_aout; bj.x_stride_f32 = q_dim;
        bj.norm_w = (has_subln && L->attn_sub_norm) ? L->attn_sub_norm : NULL;
        bj.x_norm_out = b_xnorm;
        bj.n_projs = 1;
        bj.W[0] = L->wo; bj.row_scales[0] = L->so; bj.bias[0] = NULL; bj.y_out[0] = b_x; bj.y_stride_f32[0] = d_model; bj.n_blocks[0] = d_model / VLEN;
        bj.K = q_dim; bj.add_residual = 1; bj.prep_us = 0;
        inline_barrier_init(&bj.bar);
        llm_pool_run(&ctx->pool, hvx_vrmpy_gemm_batch_worker, &bj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += bj.prep_us;
            st->t_gemv_us += (dt > bj.prep_us) ? (dt - bj.prep_us) : 0;
        }

        /* 2h+2i+2j. Fused 4-Thread Pre-FFN RMSNorm + INT8 Quant + Gate/Up vrmpy GEMM */
        t0 = qtimer_us();
        bj.x_in = b_x; bj.x_stride_f32 = d_model;
        bj.norm_w = L->ffn_norm; bj.x_norm_out = b_xnorm;
        bj.n_projs = 2;
        bj.W[0] = L->wgate; bj.row_scales[0] = L->sgate; bj.bias[0] = NULL; bj.y_out[0] = b_gate; bj.y_stride_f32[0] = d_ff; bj.n_blocks[0] = d_ff / VLEN;
        bj.W[1] = L->wup;   bj.row_scales[1] = L->sup;   bj.bias[1] = NULL; bj.y_out[1] = b_up;   bj.y_stride_f32[1] = d_ff; bj.n_blocks[1] = d_ff / VLEN;
        bj.K = d_model; bj.add_residual = 0; bj.prep_us = 0;
        inline_barrier_init(&bj.bar);
        llm_pool_run(&ctx->pool, hvx_vrmpy_gemm_batch_worker, &bj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += bj.prep_us;
            st->t_gemv_us += (dt > bj.prep_us) ? (dt - bj.prep_us) : 0;
        }

        /* 2k. Batched FFN Activation (1 single barrier for all M * d_ff elements!) */
        t0 = qtimer_us();
        ffn_act_job_t fj_act = { b_gate, b_up, M * d_ff, use_relu2 };
        llm_pool_run(&ctx->pool, hvx_ffn_act_mul_worker, &fj_act, n_threads);
        st->t_ffn_us += qtimer_us() - t0;

        /* 2l+2m. Fused 4-Thread (Optional FFN SubLN) + INT8 Quant + Down vrmpy GEMM + Residual */
        t0 = qtimer_us();
        bj.x_in = b_gate; bj.x_stride_f32 = d_ff;
        bj.norm_w = (has_subln && L->ffn_sub_norm) ? L->ffn_sub_norm : NULL;
        bj.x_norm_out = b_up;
        bj.n_projs = 1;
        bj.W[0] = L->wdown; bj.row_scales[0] = L->sdown; bj.bias[0] = NULL; bj.y_out[0] = b_x; bj.y_stride_f32[0] = d_model; bj.n_blocks[0] = d_model / VLEN;
        bj.K = d_ff; bj.add_residual = 1; bj.prep_us = 0;
        inline_barrier_init(&bj.bar);
        llm_pool_run(&ctx->pool, hvx_vrmpy_gemm_batch_worker, &bj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += bj.prep_us;
            st->t_gemv_us += (dt > bj.prep_us) ? (dt - bj.prep_us) : 0;
        }
    }

    const float *x_last = b_x + (size_t)(M - 1u) * d_model;
    if (ctx->hidden_out) {
        memcpy(ctx->hidden_out, x_last, (size_t)d_model * sizeof(float));
        hex_cache_clean(ctx->hidden_out, (size_t)d_model * sizeof(float));
    }

    /* 3. Final RMSNorm + Sharded HVX Q8_0 lm_head on LAST token */
    if (do_logits_last) {
        t0 = qtimer_us();
        float max_f = hvx_rmsnorm_f32(x_last, ctx->output_norm, b_xnorm, d_model, c->rms_norm_eps);
        st->t_norm_us += qtimer_us() - t0;

        t0 = qtimer_us();
        float lm_act_s = hvx_quant_act_i8(b_xnorm, ctx->act_i8, d_model, max_f);

        q8_lmhead_job_t lmj;
        lmj.ctx       = ctx;
        lmj.act_i8    = ctx->act_i8;
        lmj.act_scale = lm_act_s;
        llm_pool_run(&ctx->pool, hvx_q8_lmhead_multi_worker, &lmj, n_threads);

        float   best_v = -1e30f;
        int32_t best_i = -1;
        for (uint32_t t = 0; t < n_threads; t++) {
            if (lmj.t_argmax[t] >= 0 && lmj.t_max[t] > best_v) {
                best_v = lmj.t_max[t];
                best_i = lmj.t_argmax[t];
            }
        }
        st->t_lmhead_us += qtimer_us() - t0;
        st->argmax_token = best_i;
        st->argmax_logit = best_v;
    }
}

/* ============================================================================
 * Batched Multi-Token Native Q4_0 Prefill Forward Pass (M = 2..32, bit-exact with M=1!)
 * ============================================================================ */

__attribute__((noinline))
static void forward_batch_tokens_q4(
    hexrt_llm_ctx_t       *ctx,
    const int32_t         *toks,
    uint32_t               M,
    uint32_t               start_pos,
    uint32_t               n_threads,
    int                    do_logits_last,
    uint32_t               stop_after_layer,
    hexrt_llm_fwd_stats_t *st)
{
    const hexrt_llm_model_cfg_t *c = &ctx->cfg;
    const uint32_t d_model = c->d_model;
    const uint32_t d_ff    = c->d_ff;
    const uint32_t q_dim   = c->n_heads * c->head_dim;
    const uint32_t kv_dim  = c->n_kv_heads * c->head_dim;
    const int has_subln    = (c->flags & HEXRT_LLM_FLAG_HAS_SUB_NORM) != 0;
    const int use_relu2    = (c->flags & HEXRT_LLM_FLAG_ACT_RELU2)    != 0;
    const int rope_neox    = (c->flags & HEXRT_LLM_FLAG_ROPE_NEOX)    != 0;
    const int has_qk_norm  = (c->flags & HEXRT_LLM_FLAG_HAS_QK_NORM)  != 0;
    const int is_kv_q8     = (c->flags & HEXRT_LLM_FLAG_KV_Q8_0)      != 0;
    const uint32_t n_run_layers = (stop_after_layer > 0 && stop_after_layer < c->n_layers)
                                  ? stop_after_layer : c->n_layers;

    const uint32_t max_dq = (q_dim > d_model) ? q_dim : d_model;
    const size_t sz_x        = align128((size_t)M * d_model * 4u);
    const size_t sz_xnorm    = align128((size_t)M * max_dq  * 4u);
    const size_t sz_q        = align128((size_t)M * q_dim   * 4u);
    const size_t sz_k        = align128((size_t)M * kv_dim  * 4u);
    const size_t sz_v        = align128((size_t)M * kv_dim  * 4u);
    const size_t sz_aout     = align128((size_t)M * q_dim   * 4u);
    const size_t sz_gate     = align128((size_t)M * d_ff    * 4u);
    const size_t sz_up       = align128((size_t)M * d_ff    * 4u);
    const size_t sz_attn_blk = sz_q + sz_k + sz_v + sz_aout;
    const size_t sz_ffn_blk  = sz_gate + sz_up;
    const size_t sz_work     = (sz_ffn_blk > sz_attn_blk) ? sz_ffn_blk : sz_attn_blk;

    uint8_t *vbase = (uint8_t *)ctx->vtcm_ptr;
    size_t off = 0;

    float *b_x     = (float *)(vbase + off); off += sz_x;
    float *b_xnorm = (float *)(vbase + off); off += sz_xnorm;

    uint8_t *work_base = vbase + off; off += sz_work;
    float *b_q    = (float *)(work_base);
    float *b_k    = (float *)(work_base + sz_q);
    float *b_v    = (float *)(work_base + sz_q + sz_k);
    float *b_aout = (float *)(work_base + sz_q + sz_k + sz_v);
    float *b_gate = (float *)(work_base);
    float *b_up   = (float *)(work_base + sz_gate);

    q4_gemm_batch_job_t qj;
    qj.ctx          = ctx;
    qj.rms_norm_eps = c->rms_norm_eps;
    qj.act_i8       = ctx->act_i8;
    qj.act_scales   = ctx->q4_act_scales;
    qj.neg8_sum     = ctx->q4_neg8_sum;
    qj.M            = M;

    const size_t sz_wtile = align128(32u * VLEN);
    const size_t sz_yqf   = align128((size_t)M * 4u * VLEN);
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        qj.w_tile[t] = (HVX_Vector *)(vbase + off); off += sz_wtile;
    }
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        qj.y_qf[t] = (HVX_Vector *)(vbase + off); off += sz_yqf;
    }
    size_t rem_vtcm = (ctx->vtcm_acquired > off) ? (ctx->vtcm_acquired - off) : 0u;
    size_t slot_b   = (rem_vtcm / (MAX_WORKERS * 2u)) & ~(size_t)127u;
    qj.dma_slot_bytes = slot_b;
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        for (uint32_t s = 0; s < 2u; s++) {
            qj.dma_buf[t][s] = vbase + off;
            off += slot_b;
        }
    }

    uint64_t t0 = qtimer_us();
    {
        embd_batch_job_t ej = { ctx, toks, b_x, M };
        llm_pool_run(&ctx->pool, embd_batch_worker, &ej, n_threads);
    }
    st->t_embd_us += qtimer_us() - t0;

    const float attn_scale = fast_rsqrtf((float)c->head_dim);

    for (uint32_t il = 0; il < n_run_layers; il++) {
        const resolved_layer_t *L = &ctx->layers[il];

        t0 = qtimer_us();
        qj.x_in = b_x; qj.x_stride_f32 = d_model;
        qj.norm_w = L->attn_norm; qj.x_norm_out = b_xnorm;
        qj.n_projs = 3;
        qj.W[0] = L->wq; qj.bias[0] = L->bq; qj.y_out[0] = b_q; qj.y_stride_f32[0] = q_dim;  qj.n_blocks[0] = q_dim  / VLEN;
        qj.W[1] = L->wk; qj.bias[1] = L->bk; qj.y_out[1] = b_k; qj.y_stride_f32[1] = kv_dim; qj.n_blocks[1] = kv_dim / VLEN;
        qj.W[2] = L->wv; qj.bias[2] = L->bv; qj.y_out[2] = b_v; qj.y_stride_f32[2] = kv_dim; qj.n_blocks[2] = kv_dim / VLEN;
        qj.K = d_model; qj.add_residual = 0; qj.prep_us = 0;
        inline_barrier_init(&qj.bar);
        llm_pool_run(&ctx->pool, hvx_q4_gemm_batch_worker, &qj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += qj.prep_us;
            st->t_gemv_us += (dt > qj.prep_us) ? (dt - qj.prep_us) : 0;
        }

        t0 = qtimer_us();
        {
            gqa_attn_batch_job_t abj;
            abj.ctx           = ctx;
            abj.q_base        = b_q;
            abj.k_base        = b_k;
            abj.v_base        = b_v;
            abj.q_norm        = (has_qk_norm && L->q_norm && L->k_norm) ? L->q_norm : NULL;
            abj.k_norm        = (has_qk_norm && L->q_norm && L->k_norm) ? L->k_norm : NULL;
            abj.rope_cos_sin  = ctx->rope_cos_sin;
            abj.k_cache       = L->k_cache;
            abj.v_cache       = L->v_cache;
            abj.attn_out_base = b_aout;
            abj.scores_base   = ctx->attn_scores;
            abj.probs16_base  = ctx->attn_probs16;
            abj.n_heads       = c->n_heads;
            abj.n_kv_heads    = c->n_kv_heads;
            abj.head_dim      = c->head_dim;
            abj.M             = M;
            abj.start_pos     = start_pos;
            abj.max_seq       = c->max_seq;
            abj.rope_neox     = rope_neox;
            abj.rms_norm_eps  = c->rms_norm_eps;
            abj.scale         = attn_scale;
            abj.rope_us       = 0;
            inline_barrier_init(&abj.bar);
            llm_pool_run(&ctx->pool, is_kv_q8 ? hvx_gqa_attn_batch_q8_worker : hvx_gqa_attn_batch_worker, &abj, n_threads);
        }
        st->t_attn_us += qtimer_us() - t0;

        t0 = qtimer_us();
        qj.x_in = b_aout; qj.x_stride_f32 = q_dim;
        qj.norm_w = (has_subln && L->attn_sub_norm) ? L->attn_sub_norm : NULL;
        qj.x_norm_out = b_xnorm;
        qj.n_projs = 1;
        qj.W[0] = L->wo; qj.bias[0] = NULL; qj.y_out[0] = b_x; qj.y_stride_f32[0] = d_model; qj.n_blocks[0] = d_model / VLEN;
        qj.K = q_dim; qj.add_residual = 1; qj.prep_us = 0;
        inline_barrier_init(&qj.bar);
        llm_pool_run(&ctx->pool, hvx_q4_gemm_batch_worker, &qj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += qj.prep_us;
            st->t_gemv_us += (dt > qj.prep_us) ? (dt - qj.prep_us) : 0;
        }

        t0 = qtimer_us();
        qj.x_in = b_x; qj.x_stride_f32 = d_model;
        qj.norm_w = L->ffn_norm; qj.x_norm_out = b_xnorm;
        qj.n_projs = 2;
        qj.W[0] = L->wgate; qj.bias[0] = NULL; qj.y_out[0] = b_gate; qj.y_stride_f32[0] = d_ff; qj.n_blocks[0] = d_ff / VLEN;
        qj.W[1] = L->wup;   qj.bias[1] = NULL; qj.y_out[1] = b_up;   qj.y_stride_f32[1] = d_ff; qj.n_blocks[1] = d_ff / VLEN;
        qj.K = d_model; qj.add_residual = 0; qj.prep_us = 0;
        inline_barrier_init(&qj.bar);
        llm_pool_run(&ctx->pool, hvx_q4_gemm_batch_worker, &qj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += qj.prep_us;
            st->t_gemv_us += (dt > qj.prep_us) ? (dt - qj.prep_us) : 0;
        }

        t0 = qtimer_us();
        ffn_act_job_t fj_act = { b_gate, b_up, M * d_ff, use_relu2 };
        llm_pool_run(&ctx->pool, hvx_ffn_act_mul_worker, &fj_act, n_threads);
        st->t_ffn_us += qtimer_us() - t0;

        t0 = qtimer_us();
        qj.x_in = b_gate; qj.x_stride_f32 = d_ff;
        qj.norm_w = (has_subln && L->ffn_sub_norm) ? L->ffn_sub_norm : NULL;
        qj.x_norm_out = b_up;
        qj.n_projs = 1;
        qj.W[0] = L->wdown; qj.bias[0] = NULL; qj.y_out[0] = b_x; qj.y_stride_f32[0] = d_model; qj.n_blocks[0] = d_model / VLEN;
        qj.K = d_ff; qj.add_residual = 1; qj.prep_us = 0;
        inline_barrier_init(&qj.bar);
        llm_pool_run(&ctx->pool, hvx_q4_gemm_batch_worker, &qj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += qj.prep_us;
            st->t_gemv_us += (dt > qj.prep_us) ? (dt - qj.prep_us) : 0;
        }
    }

    const float *x_last = b_x + (size_t)(M - 1u) * d_model;
    if (ctx->hidden_out) {
        memcpy(ctx->hidden_out, x_last, (size_t)d_model * sizeof(float));
        hex_cache_clean(ctx->hidden_out, (size_t)d_model * sizeof(float));
    }

    if (do_logits_last) {
        t0 = qtimer_us();
        float max_f = hvx_rmsnorm_f32(x_last, ctx->output_norm, b_xnorm, d_model, c->rms_norm_eps);
        st->t_norm_us += qtimer_us() - t0;

        t0 = qtimer_us();
        float lm_act_s = hvx_quant_act_i8(b_xnorm, ctx->act_i8, d_model, max_f);

        q8_lmhead_job_t lmj;
        lmj.ctx       = ctx;
        lmj.act_i8    = ctx->act_i8;
        lmj.act_scale = lm_act_s;
        llm_pool_run(&ctx->pool, hvx_q8_lmhead_multi_worker, &lmj, n_threads);

        float   best_v = -1e30f;
        int32_t best_i = -1;
        for (uint32_t t = 0; t < n_threads; t++) {
            if (lmj.t_argmax[t] >= 0 && lmj.t_max[t] > best_v) {
                best_v = lmj.t_max[t];
                best_i = lmj.t_argmax[t];
            }
        }
        st->t_lmhead_us += qtimer_us() - t0;
        st->argmax_token = best_i;
        st->argmax_logit = best_v;
    }
}

/* ============================================================================
 * Bare-Metal Hexagon v73 HMX W8A8 Batched Prefill Forward Pass (M = 2..64 tokens!)
 * ============================================================================ */

__attribute__((noinline))
static void forward_batch_tokens_hmx(
    hexrt_llm_ctx_t       *ctx,
    const int32_t         *toks,
    uint32_t               M,
    uint32_t               start_pos,
    uint32_t               n_threads,
    int                    do_logits_last,
    uint32_t               stop_after_layer,
    hexrt_llm_fwd_stats_t *st)
{
    const hexrt_llm_model_cfg_t *c = &ctx->cfg;
    const uint32_t d_model = c->d_model;
    const uint32_t d_ff    = c->d_ff;
    const uint32_t q_dim   = c->n_heads * c->head_dim;
    const uint32_t kv_dim  = c->n_kv_heads * c->head_dim;
    const int has_subln    = (c->flags & HEXRT_LLM_FLAG_HAS_SUB_NORM) != 0;
    const int use_relu2    = (c->flags & HEXRT_LLM_FLAG_ACT_RELU2)    != 0;
    const int rope_neox    = (c->flags & HEXRT_LLM_FLAG_ROPE_NEOX)    != 0;
    const int has_qk_norm  = (c->flags & HEXRT_LLM_FLAG_HAS_QK_NORM)  != 0;
    const int is_kv_q8     = (c->flags & HEXRT_LLM_FLAG_KV_Q8_0)      != 0;
    const uint32_t n_run_layers = (stop_after_layer > 0 && stop_after_layer < c->n_layers)
                                  ? stop_after_layer : c->n_layers;

    const uint32_t max_dq = (q_dim > d_model) ? q_dim : d_model;
    const size_t sz_x        = align128((size_t)M * d_model * 4u);
    const size_t sz_xnorm    = align128((size_t)M * max_dq  * 4u);
    const size_t sz_q        = align128((size_t)M * q_dim   * 4u);
    const size_t sz_k        = align128((size_t)M * kv_dim  * 4u);
    const size_t sz_v        = align128((size_t)M * kv_dim  * 4u);
    const size_t sz_aout     = align128((size_t)M * q_dim   * 4u);
    const size_t sz_gate     = align128((size_t)M * d_ff    * 4u);
    const size_t sz_up       = align128((size_t)M * d_ff    * 4u);
    const size_t sz_attn_blk = sz_q + sz_k + sz_v + sz_aout;
    const size_t sz_ffn_blk  = sz_gate + sz_up;
    const size_t sz_work     = (sz_ffn_blk > sz_attn_blk) ? sz_ffn_blk : sz_attn_blk;

    /* 2048B-aligned VTCM base: place ALL HMX buffers FIRST inside [0, 2.2 MiB) so no HMX mxmem
     * burst can EVER cross a 4 MiB (or 1 MiB) VTCM TLB page boundary for any M in 2..64! */
    uintptr_t vraw   = (uintptr_t)ctx->vtcm_ptr;
    uintptr_t valign = (vraw + 2047u) & ~(uintptr_t)2047u;
    uint8_t *vbase   = (uint8_t *)valign;

    const int is_q4        = (c->flags & HEXRT_LLM_FLAG_WEIGHTS_Q4_0) != 0;
    const uint32_t grp_tiles = is_q4 ? Q4_HMX_GRP_TILES : HMX_MAX_GRP_TILES;
    size_t off = 0;
    hmx_w8a8_batch_job_t hj;
    hj.ctx          = ctx;
    hj.rms_norm_eps = c->rms_norm_eps;
    hj.M            = M;
    hj.is_q4        = is_q4;

    const size_t sz_wt_thr  = (size_t)2u * grp_tiles * HMX_TILE_SIZE;
    const size_t sz_out_thr = (size_t)4u * 2u * HMX_TILE_SIZE;

    /* Bank A [0 .. < 1 MiB]: vtcm_act + wt[0..1] + out[0..3] + bias + dscales.
     * For Q4_0 (grp_tiles=32, sz_wt_thr=128K), wt[0..3] all fit inside < 650 KB (zero 1 MiB crossing!),
     * saving 630 KB of VTCM so M=64 fits for models with ff=9728 (e.g. Qwen3-4B)! */
    hj.vtcm_act = vbase + off; off += (size_t)grp_tiles * HMX_TILE_SIZE;
    hj.wt_buf[0] = vbase + off; off += sz_wt_thr;
    hj.wt_buf[1] = vbase + off; off += sz_wt_thr;
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        hj.out_buf[t] = vbase + off; off += sz_out_thr;
    }
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        off = align256(off);
        hj.bias_buf[t] = vbase + off; off += 4u * 512u;
    }
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        hj.dscales_buf[t] = (float *)(vbase + off); off += 512u;
    }
    off = align2048(off);
    if (off + 2u * sz_wt_thr > 1024u * 1024u && off < 1024u * 1024u) {
        off = 1024u * 1024u;
    }
    hj.wt_buf[2] = vbase + off; off += sz_wt_thr;
    hj.wt_buf[3] = vbase + off; off += sz_wt_thr;

    const size_t sz_raw_slot = is_q4 ? ((size_t)grp_tiles * Q4_TILE_BYTES) : ((size_t)grp_tiles * 8u * VLEN);
    for (uint32_t t = 0; t < MAX_WORKERS; t++) {
        for (uint32_t s = 0; s < 2u; s++) {
            hj.raw_dma[t][s] = vbase + off; off += sz_raw_slot;
        }
    }

    off = align128(off);
    float *b_x     = (float *)(vbase + off); off += sz_x;
    float *b_xnorm = (float *)(vbase + off); off += sz_xnorm;

    uint8_t *work_base = vbase + off; off += sz_work;
    float *b_q    = (float *)(work_base);
    float *b_k    = (float *)(work_base + sz_q);
    float *b_v    = (float *)(work_base + sz_q + sz_k);
    float *b_aout = (float *)(work_base + sz_q + sz_k + sz_v);
    float *b_gate = (float *)(work_base);
    float *b_up   = (float *)(work_base + sz_gate);

    uint64_t t0;

    /* 1. 4-Thread Parallel Token Embedding Lookup for all M tokens */
    t0 = qtimer_us();
    {
        embd_batch_job_t ej = { ctx, toks, b_x, M };
        llm_pool_run(&ctx->pool, embd_batch_worker, &ej, n_threads);
    }
    st->t_embd_us += qtimer_us() - t0;

    const float attn_scale = fast_rsqrtf((float)c->head_dim);

    /* 2. Transformer Decoder Layers (HMX W8A8 64-token x 64-col systolic array!) */
    for (uint32_t il = 0; il < n_run_layers; il++) {
        const resolved_layer_t *L = &ctx->layers[il];

        /* 2a+2b+2c. Pre-Attn RMSNorm + Q/K/V HMX W8A8 GEMM */
        t0 = qtimer_us();
        hj.x_in = b_x; hj.x_stride_f32 = d_model;
        hj.norm_w = L->attn_norm; hj.x_norm_out = b_xnorm;
        hj.n_projs = 3;
        hj.W[0] = L->wq; hj.row_scales[0] = L->sq; hj.bias[0] = L->bq; hj.y_out[0] = b_q; hj.y_stride_f32[0] = q_dim;  hj.n_blocks[0] = q_dim  / VLEN;
        hj.W[1] = L->wk; hj.row_scales[1] = L->sk; hj.bias[1] = L->bk; hj.y_out[1] = b_k; hj.y_stride_f32[1] = kv_dim; hj.n_blocks[1] = kv_dim / VLEN;
        hj.W[2] = L->wv; hj.row_scales[2] = L->sv; hj.bias[2] = L->bv; hj.y_out[2] = b_v; hj.y_stride_f32[2] = kv_dim; hj.n_blocks[2] = kv_dim / VLEN;
        hj.K = d_model; hj.add_residual = 0; hj.prep_us = 0;
        phase_barrier_init(&hj.bar);
        llm_pool_run(&ctx->pool, hvx_hmx_w8a8_batch_worker, &hj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += hj.prep_us;
            st->t_gemv_us += (dt > hj.prep_us) ? (dt - hj.prep_us) : 0;
        }

        /* 2d+2e. Fused 4-Thread (Optional QK-Norm) + RoPE + KV-Store + Causal GQA Attention */
        t0 = qtimer_us();
        {
            gqa_attn_batch_job_t abj;
            abj.ctx          = ctx;
            abj.q_base       = b_q;
            abj.k_base       = b_k;
            abj.v_base       = b_v;
            abj.q_norm       = (has_qk_norm && L->q_norm && L->k_norm) ? L->q_norm : NULL;
            abj.k_norm       = (has_qk_norm && L->q_norm && L->k_norm) ? L->k_norm : NULL;
            abj.rope_cos_sin = ctx->rope_cos_sin;
            abj.k_cache      = L->k_cache;
            abj.v_cache      = L->v_cache;
            abj.attn_out_base= b_aout;
            abj.scores_base  = ctx->attn_scores;
            abj.probs16_base = ctx->attn_probs16;
            abj.n_heads      = c->n_heads;
            abj.n_kv_heads   = c->n_kv_heads;
            abj.head_dim     = c->head_dim;
            abj.start_pos    = start_pos;
            abj.M            = M;
            abj.max_seq      = c->max_seq;
            abj.scale        = attn_scale;
            abj.rms_norm_eps = c->rms_norm_eps;
            abj.rope_neox    = rope_neox;
            abj.rope_us      = 0;
            inline_barrier_init(&abj.bar);
            llm_pool_run(&ctx->pool, is_kv_q8 ? hvx_gqa_attn_batch_q8_worker : hvx_gqa_attn_batch_worker, &abj, n_threads);
            uint64_t dt = qtimer_us() - t0;
            st->t_rope_us += abj.rope_us;
            st->t_attn_us += (dt > abj.rope_us) ? (dt - abj.rope_us) : 0;
        }

        /* 2f+2g. Optional Attn SubLN + O Projection HMX W8A8 GEMM + Residual */
        t0 = qtimer_us();
        hj.x_in = b_aout; hj.x_stride_f32 = q_dim;
        hj.norm_w = (has_subln && L->attn_sub_norm) ? L->attn_sub_norm : NULL;
        hj.x_norm_out = b_xnorm;
        hj.n_projs = 1;
        hj.W[0] = L->wo; hj.row_scales[0] = L->so; hj.bias[0] = NULL; hj.y_out[0] = b_x; hj.y_stride_f32[0] = d_model; hj.n_blocks[0] = d_model / VLEN;
        hj.K = q_dim; hj.add_residual = 1; hj.prep_us = 0;
        phase_barrier_init(&hj.bar);
        llm_pool_run(&ctx->pool, hvx_hmx_w8a8_batch_worker, &hj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += hj.prep_us;
            st->t_gemv_us += (dt > hj.prep_us) ? (dt - hj.prep_us) : 0;
        }

        /* 2h+2i+2j. Pre-FFN RMSNorm + Gate/Up HMX W8A8 GEMM */
        t0 = qtimer_us();
        hj.x_in = b_x; hj.x_stride_f32 = d_model;
        hj.norm_w = L->ffn_norm; hj.x_norm_out = b_xnorm;
        hj.n_projs = 2;
        hj.W[0] = L->wgate; hj.row_scales[0] = L->sgate; hj.bias[0] = NULL; hj.y_out[0] = b_gate; hj.y_stride_f32[0] = d_ff; hj.n_blocks[0] = d_ff / VLEN;
        hj.W[1] = L->wup;   hj.row_scales[1] = L->sup;   hj.bias[1] = NULL; hj.y_out[1] = b_up;   hj.y_stride_f32[1] = d_ff; hj.n_blocks[1] = d_ff / VLEN;
        hj.K = d_model; hj.add_residual = 0; hj.prep_us = 0;
        phase_barrier_init(&hj.bar);
        llm_pool_run(&ctx->pool, hvx_hmx_w8a8_batch_worker, &hj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += hj.prep_us;
            st->t_gemv_us += (dt > hj.prep_us) ? (dt - hj.prep_us) : 0;
        }

        /* 2k. Batched FFN Activation (1 single barrier for all M * d_ff elements!) */
        t0 = qtimer_us();
        ffn_act_job_t fj_act = { b_gate, b_up, M * d_ff, use_relu2 };
        llm_pool_run(&ctx->pool, hvx_ffn_act_mul_worker, &fj_act, n_threads);
        st->t_ffn_us += qtimer_us() - t0;

        /* 2l+2m. Optional FFN SubLN + Down Projection HMX W8A8 GEMM + Residual */
        t0 = qtimer_us();
        hj.x_in = b_gate; hj.x_stride_f32 = d_ff;
        hj.norm_w = (has_subln && L->ffn_sub_norm) ? L->ffn_sub_norm : NULL;
        hj.x_norm_out = b_up;
        hj.n_projs = 1;
        hj.W[0] = L->wdown; hj.row_scales[0] = L->sdown; hj.bias[0] = NULL; hj.y_out[0] = b_x; hj.y_stride_f32[0] = d_model; hj.n_blocks[0] = d_model / VLEN;
        hj.K = d_ff; hj.add_residual = 1; hj.prep_us = 0;
        phase_barrier_init(&hj.bar);
        llm_pool_run(&ctx->pool, hvx_hmx_w8a8_batch_worker, &hj, n_threads);
        {
            uint64_t dt = qtimer_us() - t0;
            st->t_norm_us += hj.prep_us;
            st->t_gemv_us += (dt > hj.prep_us) ? (dt - hj.prep_us) : 0;
        }
    }

    const float *x_last = b_x + (size_t)(M - 1u) * d_model;
    if (ctx->hidden_out) {
        memcpy(ctx->hidden_out, x_last, (size_t)d_model * sizeof(float));
        hex_cache_clean(ctx->hidden_out, (size_t)d_model * sizeof(float));
    }

    /* 3. Final RMSNorm + Sharded HVX Q8_0 lm_head on LAST token */
    if (do_logits_last) {
        t0 = qtimer_us();
        float max_f = hvx_rmsnorm_f32(x_last, ctx->output_norm, b_xnorm, d_model, c->rms_norm_eps);
        st->t_norm_us += qtimer_us() - t0;

        t0 = qtimer_us();
        float lm_act_s = hvx_quant_act_i8(b_xnorm, ctx->act_i8, d_model, max_f);

        q8_lmhead_job_t lmj;
        lmj.ctx       = ctx;
        lmj.act_i8    = ctx->act_i8;
        lmj.act_scale = lm_act_s;
        llm_pool_run(&ctx->pool, hvx_q8_lmhead_multi_worker, &lmj, n_threads);

        float   best_v = -1e30f;
        int32_t best_i = -1;
        for (uint32_t t = 0; t < n_threads; t++) {
            if (lmj.t_argmax[t] >= 0 && lmj.t_max[t] > best_v) {
                best_v = lmj.t_max[t];
                best_i = lmj.t_argmax[t];
            }
        }
        st->t_lmhead_us += qtimer_us() - t0;
        st->argmax_token = best_i;
        st->argmax_logit = best_v;
    }
}

/* ============================================================================
 * FastRPC Method Handlers
 * ============================================================================ */

static int handle_open(remote_arg *pra) {
    hexrt_llm_ctx_t *ctx = (hexrt_llm_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return AEE_ENOMEMORY;

    qurt_sysenv_max_hthreads_t th;
    memset(&th, 0, sizeof(th));
    qurt_sysenv_get_max_hw_threads(&th);
    ctx->hw_threads     = th.max_hthreads;
    ctx->hvx_units_128b = (qurt_hvx_get_units() >> 8) & 0xFFu;

    dsp_power_up(ctx);
    dsp_acquire_vtcm(ctx);

    uint32_t pool_n = (ctx->hvx_units_128b >= 4u) ? 4u : (ctx->hvx_units_128b ? ctx->hvx_units_128b : 4u);
    int rc = llm_pool_init(&ctx->pool, pool_n);
    if (rc != AEE_SUCCESS) {
        if (ctx->vtcm_rctx) HAP_compute_res_release(ctx->vtcm_rctx);
        free(ctx);
        return rc;
    }

    remote_handle64 h = (remote_handle64)(uintptr_t)ctx;
    memcpy(&pra[2], &h, sizeof(h));
    return AEE_SUCCESS;
}

static int handle_close(remote_handle64 h) {
    hexrt_llm_ctx_t *ctx = (hexrt_llm_ctx_t *)(uintptr_t)h;
    if (!ctx) return AEE_SUCCESS;

    llm_pool_destroy(&ctx->pool);

    if (ctx->scratch_heap) {
        free(ctx->scratch_heap);
        ctx->scratch_heap = NULL;
    }
    if (ctx->cached_scratch) {
        free(ctx->cached_scratch);
        ctx->cached_scratch = NULL;
    }
    if (ctx->dma_desc_mem) {
        free(ctx->dma_desc_mem);
        ctx->dma_desc_mem = NULL;
    }

    for (uint32_t i = 0; i < HEXRT_LLM_MAX_BANKS; i++) {
        if (ctx->banks[i].in_use) {
            HAP_munmap(ctx->banks[i].va, (int)ctx->banks[i].size);
            ctx->banks[i].in_use = 0;
        }
    }

    if (ctx->vtcm_rctx) {
        HAP_compute_res_release(ctx->vtcm_rctx);
        ctx->vtcm_rctx = 0;
    }
    dsp_power_down(ctx);

    free(ctx);
    return AEE_SUCCESS;
}

static int handle_set_power(hexrt_llm_ctx_t *ctx, remote_arg *pra) {
    if (!ctx) return AEE_EBADSTATE;
    if (pra[0].buf.nLen < (int)sizeof(hexrt_llm_power_req_t)) return AEE_EBADPARM;
    const hexrt_llm_power_req_t *req = (const hexrt_llm_power_req_t *)pra[0].buf.pv;
    if (req->active) {
        dsp_power_up(ctx);
    } else {
        dsp_power_down(ctx);
    }
    return AEE_SUCCESS;
}

static int handle_hwinfo(hexrt_llm_ctx_t *ctx, remote_arg *pra) {
    if (pra[0].buf.nLen < (int)sizeof(hexrt_llm_hwinfo_t)) return AEE_EBADPARM;
    hexrt_llm_hwinfo_t *info = (hexrt_llm_hwinfo_t *)pra[0].buf.pv;
    info->hw_threads          = ctx->hw_threads;
    info->hvx_units_128b      = ctx->hvx_units_128b;
    info->vtcm_total_bytes    = ctx->vtcm_total;
    info->vtcm_acquired_bytes = ctx->vtcm_acquired;
    info->qtimer_us           = qtimer_us();
    info->arch_version        = __HEXAGON_ARCH__;
    info->max_banks           = HEXRT_LLM_MAX_BANKS;
    return AEE_SUCCESS;
}

static int handle_map_bank(hexrt_llm_ctx_t *ctx, remote_arg *pra) {
    if (pra[0].buf.nLen < (int)sizeof(hexrt_llm_map_bank_req_t))  return AEE_EBADPARM;
    if (pra[1].buf.nLen < (int)sizeof(hexrt_llm_map_bank_resp_t)) return AEE_EBADPARM;

    const hexrt_llm_map_bank_req_t *req = (const hexrt_llm_map_bank_req_t *)pra[0].buf.pv;
    hexrt_llm_map_bank_resp_t *resp     = (hexrt_llm_map_bank_resp_t *)pra[1].buf.pv;

    if (req->fd < 0 || req->size == 0 || req->size > 0x7FFFFFFFu) return AEE_EBADPARM;

    int slot = -1;
    for (int i = 0; i < HEXRT_LLM_MAX_BANKS; i++) {
        if (!ctx->banks[i].in_use) { slot = i; break; }
    }
    if (slot < 0) return AEE_ENOMEMORY;

    void *va = HAP_mmap(NULL, (int)req->size, HAP_PROT_READ | HAP_PROT_WRITE, 0, req->fd, 0);
    if (va == (void *)-1 || va == NULL) {
        return AEE_EFAILED;
    }

    ctx->banks[slot].fd     = req->fd;
    ctx->banks[slot].size   = req->size;
    ctx->banks[slot].va     = (uint8_t *)va;
    ctx->banks[slot].in_use = 1;

    resp->bank_id = (uint32_t)slot;
    resp->dsp_va  = (uint32_t)(uintptr_t)va;
    return AEE_SUCCESS;
}

static int handle_unmap_bank(hexrt_llm_ctx_t *ctx, remote_arg *pra) {
    if (pra[0].buf.nLen < (int)sizeof(hexrt_llm_unmap_bank_req_t)) return AEE_EBADPARM;
    const hexrt_llm_unmap_bank_req_t *req = (const hexrt_llm_unmap_bank_req_t *)pra[0].buf.pv;
    if (req->bank_id >= HEXRT_LLM_MAX_BANKS || !ctx->banks[req->bank_id].in_use) return AEE_EBADPARM;

    HAP_munmap(ctx->banks[req->bank_id].va, (int)ctx->banks[req->bank_id].size);
    ctx->banks[req->bank_id].in_use = 0;
    ctx->banks[req->bank_id].va     = NULL;
    ctx->banks[req->bank_id].size   = 0;
    ctx->banks[req->bank_id].fd     = -1;
    return AEE_SUCCESS;
}

static size_t align128(size_t n) { return (n + 127u) & ~(size_t)127u; }

__attribute__((noinline))
static int handle_init_model(hexrt_llm_ctx_t *ctx, remote_arg *pra) {
    /* in: [0]=hexrt_llm_model_cfg_t, [1]=hexrt_llm_layer_desc_t[n_layers] */
    if (pra[0].buf.nLen < (int)sizeof(hexrt_llm_model_cfg_t)) return AEE_EBADPARM;

    const hexrt_llm_model_cfg_t *cfg = (const hexrt_llm_model_cfg_t *)pra[0].buf.pv;
    if (cfg->n_layers == 0 || cfg->n_layers > HEXRT_LLM_MAX_LAYERS) return AEE_EBADPARM;
    if (cfg->d_model == 0 || (cfg->d_model % 128u) != 0)            return AEE_EBADPARM;
    if (cfg->d_ff == 0    || (cfg->d_ff % 128u) != 0)               return AEE_EBADPARM;
    if (cfg->head_dim == 0 || (cfg->head_dim % 64u) != 0 || cfg->head_dim > 256u) return AEE_EBADPARM;
    if (cfg->n_kv_heads == 0 || (cfg->n_heads % cfg->n_kv_heads) != 0) return AEE_EBADPARM;
    if (cfg->n_embd_shards == 0 || cfg->n_embd_shards > HEXRT_LLM_MAX_EMBD_SHARDS) return AEE_EBADPARM;
    if (cfg->n_lmhead_shards == 0 || cfg->n_lmhead_shards > HEXRT_LLM_MAX_EMBD_SHARDS) return AEE_EBADPARM;
    if ((size_t)pra[1].buf.nLen < (size_t)cfg->n_layers * sizeof(hexrt_llm_layer_desc_t)) return AEE_EBADPARM;

    const hexrt_llm_layer_desc_t *descs = (const hexrt_llm_layer_desc_t *)pra[1].buf.pv;
    ctx->cfg = *cfg;
    ctx->model_ready = 0;

    const uint32_t q_dim  = cfg->n_heads * cfg->head_dim;
    const uint32_t kv_dim = cfg->n_kv_heads * cfg->head_dim;
    if ((q_dim % 128u) != 0 || (kv_dim % 128u) != 0) return AEE_EBADPARM;

    /* Resolve global tensors */
    for (uint32_t s = 0; s < cfg->n_embd_shards; s++) {
        uint32_t r = cfg->embd_shard_rows[s];
        size_t eb = (cfg->flags & HEXRT_LLM_FLAG_EMBD_F16)
                    ? ((size_t)r * cfg->d_model * 2u)
                    : ((size_t)r * cfg->d_model);
        ctx->tok_embd_ptr[s] = (const uint8_t *)resolve_ref(ctx, cfg->tok_embd[s], eb, 0);
        if (ref_invalid(ctx->tok_embd_ptr[s])) return AEE_EBADPARM;
        if (!(cfg->flags & HEXRT_LLM_FLAG_EMBD_F16)) {
            ctx->tok_embd_s_ptr[s] = (const float *)resolve_ref(ctx, cfg->tok_embd_scales[s], (size_t)r * 4u, 0);
            if (ref_invalid(ctx->tok_embd_s_ptr[s])) return AEE_EBADPARM;
        }
    }

    for (uint32_t s = 0; s < cfg->n_lmhead_shards; s++) {
        uint32_t r = cfg->lmhead_shard_rows[s];
        if ((r % 128u) != 0) return AEE_EBADPARM;
        ctx->lm_head_ptr[s]   = (const int8_t *)resolve_ref(ctx, cfg->lm_head[s], (size_t)r * cfg->d_model, 0);
        ctx->lm_head_s_ptr[s] = (const float  *)resolve_ref(ctx, cfg->lm_head_scales[s], (size_t)r * 4u, 0);
        if (ref_invalid(ctx->lm_head_ptr[s]) || ref_invalid(ctx->lm_head_s_ptr[s])) return AEE_EBADPARM;
    }

    ctx->output_norm  = (const float *)resolve_ref(ctx, cfg->output_norm,  (size_t)cfg->d_model * 4u, 0);
    ctx->logits_out   = (float       *)resolve_ref(ctx, cfg->logits_out,   (size_t)cfg->vocab_size * 4u, 0);
    ctx->hidden_out   = (float       *)resolve_ref(ctx, cfg->hidden_out,   (size_t)cfg->d_model * 4u, 1);
    ctx->rope_cos_sin = (const float *)resolve_ref(ctx, cfg->rope_cos_sin, (size_t)cfg->max_seq * cfg->head_dim * 4u, 0);
    if (ref_invalid(ctx->output_norm) || ref_invalid(ctx->logits_out) ||
        ref_invalid(ctx->hidden_out)  || ref_invalid(ctx->rope_cos_sin)) {
        return AEE_EBADPARM;
    }

    /* Resolve every layer */
    const int is_q4    = (cfg->flags & HEXRT_LLM_FLAG_WEIGHTS_Q4_0) != 0;
    const int is_kv_q8 = (cfg->flags & HEXRT_LLM_FLAG_KV_Q8_0)      != 0;
    const size_t kv_bytes = is_kv_q8
        ? kv_cache_q8_total_bytes(cfg->n_kv_heads, cfg->max_seq, cfg->head_dim)
        : ((size_t)cfg->max_seq * kv_dim * sizeof(uint16_t));
    for (uint32_t il = 0; il < cfg->n_layers; il++) {
        const hexrt_llm_layer_desc_t *d = &descs[il];
        resolved_layer_t *L = &ctx->layers[il];

        L->attn_norm     = (const float   *)resolve_ref(ctx, d->attn_norm,     (size_t)cfg->d_model * 4u, 0);
        L->attn_sub_norm = (const float   *)resolve_ref(ctx, d->attn_sub_norm, (size_t)q_dim * 4u, 1);
        L->ffn_norm      = (const float   *)resolve_ref(ctx, d->ffn_norm,      (size_t)cfg->d_model * 4u, 0);
        L->ffn_sub_norm  = (const float   *)resolve_ref(ctx, d->ffn_sub_norm,  (size_t)cfg->d_ff * 4u, 1);

        size_t sz_wq    = is_q4 ? ((size_t)(q_dim / 128u)       * (cfg->d_model / 32u) * Q4_TILE_BYTES) : ((size_t)q_dim       * (cfg->d_model / 4u));
        size_t sz_wkv   = is_q4 ? ((size_t)(kv_dim / 128u)      * (cfg->d_model / 32u) * Q4_TILE_BYTES) : ((size_t)kv_dim      * (cfg->d_model / 4u));
        size_t sz_wo    = is_q4 ? ((size_t)(cfg->d_model / 128u)* (q_dim / 32u)        * Q4_TILE_BYTES) : ((size_t)cfg->d_model * (q_dim / 4u));
        size_t sz_wff   = is_q4 ? ((size_t)(cfg->d_ff / 128u)   * (cfg->d_model / 32u) * Q4_TILE_BYTES) : ((size_t)cfg->d_ff   * (cfg->d_model / 4u));
        size_t sz_wdown = is_q4 ? ((size_t)(cfg->d_model / 128u)* (cfg->d_ff / 32u)    * Q4_TILE_BYTES) : ((size_t)cfg->d_model * (cfg->d_ff / 4u));

        L->wq = (const uint8_t *)resolve_ref(ctx, d->wq, sz_wq, 0);
        L->sq = (const float   *)resolve_ref(ctx, d->sq, (size_t)q_dim  * 4u, is_q4);
        L->wk = (const uint8_t *)resolve_ref(ctx, d->wk, sz_wkv, 0);
        L->sk = (const float   *)resolve_ref(ctx, d->sk, (size_t)kv_dim * 4u, is_q4);
        L->wv = (const uint8_t *)resolve_ref(ctx, d->wv, sz_wkv, 0);
        L->sv = (const float   *)resolve_ref(ctx, d->sv, (size_t)kv_dim * 4u, is_q4);
        L->wo = (const uint8_t *)resolve_ref(ctx, d->wo, sz_wo, 0);
        L->so = (const float   *)resolve_ref(ctx, d->so, (size_t)cfg->d_model * 4u, is_q4);

        L->wgate = (const uint8_t *)resolve_ref(ctx, d->wgate, sz_wff, 0);
        L->sgate = (const float   *)resolve_ref(ctx, d->sgate, (size_t)cfg->d_ff * 4u, is_q4);
        L->wup   = (const uint8_t *)resolve_ref(ctx, d->wup,   sz_wff, 0);
        L->sup   = (const float   *)resolve_ref(ctx, d->sup,   (size_t)cfg->d_ff * 4u, is_q4);
        L->wdown = (const uint8_t *)resolve_ref(ctx, d->wdown, sz_wdown, 0);
        L->sdown = (const float   *)resolve_ref(ctx, d->sdown, (size_t)cfg->d_model * 4u, is_q4);

        L->bq     = (const float *)resolve_ref(ctx, d->bq,     (size_t)q_dim * 4u, 1);
        L->bk     = (const float *)resolve_ref(ctx, d->bk,     (size_t)kv_dim * 4u, 1);
        L->bv     = (const float *)resolve_ref(ctx, d->bv,     (size_t)kv_dim * 4u, 1);
        L->q_norm = (const float *)resolve_ref(ctx, d->q_norm, (size_t)cfg->head_dim * 4u, 1);
        L->k_norm = (const float *)resolve_ref(ctx, d->k_norm, (size_t)cfg->head_dim * 4u, 1);

        L->k_cache = (uint16_t *)resolve_ref(ctx, d->k_cache, kv_bytes, 0);
        L->v_cache = (uint16_t *)resolve_ref(ctx, d->v_cache, kv_bytes, 0);

        if (ref_invalid(L->attn_norm) || ref_invalid(L->attn_sub_norm) ||
            ref_invalid(L->ffn_norm)  || ref_invalid(L->ffn_sub_norm)  ||
            ref_invalid(L->wq) || ref_invalid(L->sq) || ref_invalid(L->wk) || ref_invalid(L->sk) ||
            ref_invalid(L->wv) || ref_invalid(L->sv) || ref_invalid(L->wo) || ref_invalid(L->so) ||
            ref_invalid(L->wgate) || ref_invalid(L->sgate) || ref_invalid(L->wup) || ref_invalid(L->sup) ||
            ref_invalid(L->wdown) || ref_invalid(L->sdown) ||
            ref_invalid(L->bq) || ref_invalid(L->bk) || ref_invalid(L->bv) ||
            ref_invalid(L->q_norm) || ref_invalid(L->k_norm) ||
            ref_invalid(L->k_cache) || ref_invalid(L->v_cache)) {
            return AEE_EBADPARM;
        }
    }

    /* Partition VTCM (or aligned heap fallback) for LUTs + activations + attention scores */
    uint32_t max_k = cfg->d_model;
    if (cfg->d_ff > max_k) max_k = cfg->d_ff;
    if (q_dim > max_k)     max_k = q_dim;

    size_t sz_luts   = is_q4 ? 0u : align128((size_t)(max_k / 2u) * 128u);
    size_t sz_x      = align128((size_t)cfg->d_model * 4u);
    size_t sz_xnorm  = align128((size_t)max_k * 4u);
    size_t sz_q      = align128((size_t)q_dim * 4u);
    size_t sz_k      = align128((size_t)kv_dim * 4u);
    size_t sz_v      = align128((size_t)kv_dim * 4u);
    size_t sz_aout   = align128((size_t)q_dim * 4u);
    size_t sz_gate   = align128((size_t)cfg->d_ff * 4u);
    size_t sz_up     = align128((size_t)cfg->d_ff * 4u);

    size_t total_scratch = sz_luts + sz_x + sz_xnorm + sz_q + sz_k + sz_v +
                           sz_aout + sz_gate + sz_up;

    /* Scalar-accessed scratch (act_i8[MAX_BATCH_M][max_k], Q4_0 block scales/sums, attn_scores, attn_probs16) in L1D/L2-cached heap! */
    size_t s_stride   = (cfg->max_seq + 63u) & ~63u;
    size_t sz_acti8   = align128((size_t)MAX_BATCH_M * max_k);
    size_t sz_q4_sc   = align128((size_t)MAX_BATCH_M * (max_k / 32u) * sizeof(float));
    size_t sz_q4_z    = align128((size_t)MAX_BATCH_M * (max_k / 32u) * sizeof(int32_t));
    size_t sz_scores  = align128((size_t)MAX_WORKERS * 4u * s_stride * 4u);
    size_t sz_probs16 = is_kv_q8 ? 128u : align128((size_t)MAX_WORKERS * 4u * s_stride * 2u);

    uint8_t *base = NULL;
    if (ctx->scratch_heap) {
        free(ctx->scratch_heap);
        ctx->scratch_heap = NULL;
    }
    if (ctx->cached_scratch) {
        free(ctx->cached_scratch);
        ctx->cached_scratch = NULL;
    }
    if (ctx->dma_desc_mem) {
        free(ctx->dma_desc_mem);
        ctx->dma_desc_mem = NULL;
    }

    ctx->cached_scratch = (uint8_t *)memalign(128, sz_acti8 + sz_q4_sc + sz_q4_z + sz_scores + sz_probs16);
    if (!ctx->cached_scratch) return AEE_ENOMEMORY;
    ctx->act_i8        = (int8_t   *)(ctx->cached_scratch);
    ctx->q4_act_scales = (float    *)(ctx->cached_scratch + sz_acti8);
    ctx->q4_neg8_sum   = (int32_t  *)(ctx->cached_scratch + sz_acti8 + sz_q4_sc);
    ctx->attn_scores   = (float    *)(ctx->cached_scratch + sz_acti8 + sz_q4_sc + sz_q4_z);
    ctx->attn_probs16  = (uint16_t *)(ctx->cached_scratch + sz_acti8 + sz_q4_sc + sz_q4_z + sz_scores);

    if (ctx->vtcm_ptr && ctx->vtcm_acquired >= total_scratch) {
        base = (uint8_t *)ctx->vtcm_ptr;
    } else {
        ctx->scratch_heap = (uint8_t *)memalign(128, total_scratch);
        if (!ctx->scratch_heap) return AEE_ENOMEMORY;
        base = ctx->scratch_heap;
    }
    ctx->scratch_size = total_scratch;

    size_t off = 0;
    ctx->vtcm_luts   = (int16_t *)(base + off); off += sz_luts;
    ctx->x           = (float   *)(base + off); off += sz_x;
    ctx->x_norm      = (float   *)(base + off); off += sz_xnorm;
    ctx->q           = (float   *)(base + off); off += sz_q;
    ctx->k           = (float   *)(base + off); off += sz_k;
    ctx->v           = (float   *)(base + off); off += sz_v;
    ctx->attn_out    = (float   *)(base + off); off += sz_aout;
    ctx->gate        = (float   *)(base + off); off += sz_gate;
    ctx->up          = (float   *)(base + off); off += sz_up;

    /* Carve remaining VTCM into 4-thread x 2-slot double-buffered Hardware User-DMA staging buffers!
     * Descriptors sit in L2-cached heap (1 cache line = 64B per slot, zero false sharing). */
    ctx->dma_slot_bytes = 0;
    if (ctx->dma_desc_mem) {
        free(ctx->dma_desc_mem);
        ctx->dma_desc_mem = NULL;
    }
    if (base == (uint8_t *)ctx->vtcm_ptr && ctx->vtcm_acquired > off + 16384u * MAX_WORKERS * 2u) {
        ctx->dma_desc_mem = (uint8_t *)memalign(64, MAX_WORKERS * 2u * 64u);
        if (ctx->dma_desc_mem) {
            memset(ctx->dma_desc_mem, 0, MAX_WORKERS * 2u * 64u);
            for (uint32_t t = 0; t < MAX_WORKERS; t++) {
                for (uint32_t s = 0; s < 2u; s++) {
                    ctx->dma_desc[t][s] = (hex_dma_desc_1d_t *)(ctx->dma_desc_mem + (t * 2u + s) * 64u);
                }
            }
            size_t rem  = ctx->vtcm_acquired - off;
            size_t slot = (rem / (MAX_WORKERS * 2u)) & ~(size_t)127u;
            if (slot >= 16384u) {
                ctx->dma_slot_bytes = slot;
                for (uint32_t t = 0; t < MAX_WORKERS; t++) {
                    for (uint32_t s = 0; s < 2u; s++) {
                        ctx->dma_buf[t][s] = base + off;
                        off += slot;
                    }
                }
            }
        }
    }

    /* Determine largest vrmpy prefill batch size M in {32, 24, 16, 8, 4, 2} fitting in VTCM + DMA */
    ctx->batch_max_m = 1u;
    if (base == (uint8_t *)ctx->vtcm_ptr && ctx->dma_desc_mem) {
        const uint32_t max_dq = (q_dim > cfg->d_model) ? q_dim : cfg->d_model;
        size_t max_blk  = is_q4
                          ? align128((size_t)((max_k / 32u < Q4_DMA_KTILES) ? (max_k / 32u) : Q4_DMA_KTILES) * Q4_TILE_BYTES)
                          : align128((size_t)(max_k / 4u) * VLEN);
        size_t need_dma = max_blk * MAX_WORKERS * 2u;
        size_t sz_wtile = is_q4
                          ? (align128(32u * VLEN) * MAX_WORKERS)
                          : (align128((size_t)4u * VRMPY_KTILE_KG * VLEN) * MAX_WORKERS);
        static const uint32_t k_try_m[] = { 32u, 24u, 16u, 8u, 4u, 2u };
        for (size_t i = 0; i < sizeof(k_try_m) / sizeof(k_try_m[0]); i++) {
            uint32_t try_m = k_try_m[i];
            size_t a_blk = align128((size_t)try_m * q_dim * 4u)
                         + align128((size_t)try_m * kv_dim * 4u)
                         + align128((size_t)try_m * kv_dim * 4u)
                         + align128((size_t)try_m * q_dim * 4u);
            size_t f_blk = align128((size_t)try_m * cfg->d_ff * 4u)
                         + align128((size_t)try_m * cfg->d_ff * 4u);
            size_t need_m = align128((size_t)try_m * cfg->d_model * 4u)
                          + align128((size_t)try_m * max_dq * 4u)
                          + ((f_blk > a_blk) ? f_blk : a_blk)
                          + sz_wtile
                          + align128((size_t)try_m * 4u * VLEN) * MAX_WORKERS
                          + need_dma;
            if (need_m <= ctx->vtcm_acquired) {
                ctx->batch_max_m = try_m;
                break;
            }
        }
    }

    /* Determine largest HMX W8A8 prefill batch size M in {64, 48, 32, 16, 8, 4} fitting in VTCM (2-bit & Q4_0) */
    ctx->hmx_max_m = 1u;
    if (ctx->has_hmx && base == (uint8_t *)ctx->vtcm_ptr && ctx->dma_desc_mem) {
        uintptr_t vraw   = (uintptr_t)ctx->vtcm_ptr;
        uintptr_t valign = (vraw + 2047u) & ~(uintptr_t)2047u;
        size_t v_avail   = (ctx->vtcm_acquired > (size_t)(valign - vraw))
                           ? (ctx->vtcm_acquired - (size_t)(valign - vraw)) : 0u;
        const uint32_t max_dq    = (q_dim > cfg->d_model) ? q_dim : cfg->d_model;
        const uint32_t grp_tiles = is_q4 ? Q4_HMX_GRP_TILES : HMX_MAX_GRP_TILES;
        const size_t sz_wt_thr   = (size_t)2u * grp_tiles * HMX_TILE_SIZE;
        const size_t sz_raw_slot = is_q4 ? ((size_t)grp_tiles * Q4_TILE_BYTES) : ((size_t)grp_tiles * 8u * VLEN);
        size_t bank_a_end = align2048((size_t)grp_tiles * HMX_TILE_SIZE
                                    + 2u * sz_wt_thr
                                    + (size_t)MAX_WORKERS * 4u * 2u * HMX_TILE_SIZE
                                    + (size_t)MAX_WORKERS * 4u * 512u
                                    + (size_t)MAX_WORKERS * 512u + 1024u);
        if (bank_a_end + 2u * sz_wt_thr > 1024u * 1024u && bank_a_end < 1024u * 1024u) {
            bank_a_end = 1024u * 1024u;
        }
        const size_t hmx_ws = bank_a_end
                            + 2u * sz_wt_thr
                            + (size_t)MAX_WORKERS * 2u * sz_raw_slot
                            + 4096u;
        static const uint32_t k_try_hmx[] = { 64u, 48u, 32u, 16u, 8u, 4u };
        for (size_t i = 0; i < sizeof(k_try_hmx) / sizeof(k_try_hmx[0]); i++) {
            uint32_t try_m = k_try_hmx[i];
            size_t a_blk = align128((size_t)try_m * q_dim * 4u)
                         + align128((size_t)try_m * kv_dim * 4u)
                         + align128((size_t)try_m * kv_dim * 4u)
                         + align128((size_t)try_m * q_dim * 4u);
            size_t f_blk = align128((size_t)try_m * cfg->d_ff * 4u)
                         + align128((size_t)try_m * cfg->d_ff * 4u);
            size_t need_m = align2048(align128((size_t)try_m * cfg->d_model * 4u)
                                    + align128((size_t)try_m * max_dq * 4u)
                                    + ((f_blk > a_blk) ? f_blk : a_blk))
                          + hmx_ws;
            if (need_m <= v_avail) {
                ctx->hmx_max_m = try_m;
                break;
            }
        }
    }

    ctx->model_ready = 1;
    return AEE_SUCCESS;
}

static int handle_forward_tokens(hexrt_llm_ctx_t *ctx, remote_arg *pra) {
    /* in: [0]=hexrt_llm_fwd_req_t, [1]=int32_t[n_tokens]; out: [2]=hexrt_llm_fwd_stats_t */
    if (!ctx->model_ready) return AEE_EBADSTATE;
    if (pra[0].buf.nLen < (int)sizeof(hexrt_llm_fwd_req_t))   return AEE_EBADPARM;
    if (pra[2].buf.nLen < (int)sizeof(hexrt_llm_fwd_stats_t)) return AEE_EBADPARM;

    const hexrt_llm_fwd_req_t *req = (const hexrt_llm_fwd_req_t *)pra[0].buf.pv;
    const int32_t *toks            = (const int32_t *)pra[1].buf.pv;
    hexrt_llm_fwd_stats_t *st      = (hexrt_llm_fwd_stats_t *)pra[2].buf.pv;

    if (req->n_tokens == 0) return AEE_EBADPARM;
    if ((size_t)pra[1].buf.nLen < (size_t)req->n_tokens * sizeof(int32_t)) return AEE_EBADPARM;
    if (req->start_pos + req->n_tokens > ctx->cfg.max_seq) return AEE_EBADPARM;

    uint32_t nt = req->n_threads ? req->n_threads : ctx->cfg.n_threads;
    if (nt == 0 || nt > ctx->pool.n_threads) nt = ctx->pool.n_threads;

    memset(st, 0, sizeof(*st));
    st->argmax_token = -1;

    if (!ctx->power_voted) {
        dsp_power_up(ctx);
    }

    uint64_t t_all0 = qtimer_us();
    llm_pool_begin(&ctx->pool);

    const int is_q4 = (ctx->cfg.flags & HEXRT_LLM_FLAG_WEIGHTS_Q4_0) != 0;
    const uint32_t hmx_min_m = is_q4 ? 8u : 2u;

    int hmx_locked = 0;
    if (req->n_tokens >= hmx_min_m && ctx->has_hmx && ctx->hmx_max_m >= hmx_min_m && ctx->vtcm_rctx) {
        if (HAP_compute_res_hmx_lock(ctx->vtcm_rctx) == 0) {
            hmx_locked = 1;
        }
    }

    uint32_t i = 0;
    while (i < req->n_tokens) {
        uint32_t rem = req->n_tokens - i;
        if (rem >= hmx_min_m && hmx_locked) {
            uint32_t M = (rem > ctx->hmx_max_m) ? ctx->hmx_max_m : rem;
            int do_logits = (req->compute_logits_last && (i + M == req->n_tokens)) ? 1 : 0;
            forward_batch_tokens_hmx(ctx, toks + i, M, req->start_pos + i, nt, do_logits, req->stop_after_layer, st);
            i += M;
        } else if (rem >= 2u && ctx->batch_max_m >= 2u) {
            uint32_t M = (rem > ctx->batch_max_m) ? ctx->batch_max_m : rem;
            int do_logits = (req->compute_logits_last && (i + M == req->n_tokens)) ? 1 : 0;
            if (is_q4) {
                forward_batch_tokens_q4(ctx, toks + i, M, req->start_pos + i, nt, do_logits, req->stop_after_layer, st);
            } else {
                forward_batch_tokens(ctx, toks + i, M, req->start_pos + i, nt, do_logits, req->stop_after_layer, st);
            }
            i += M;
        } else {
            int do_logits = (req->compute_logits_last && (i + 1u == req->n_tokens)) ? 1 : 0;
            forward_one_token(ctx, toks[i], req->start_pos + i, nt, do_logits, req->stop_after_layer, st);
            i += 1u;
        }
    }

    if (hmx_locked) {
        HAP_compute_res_hmx_unlock(ctx->vtcm_rctx);
    }
    llm_pool_end(&ctx->pool);
    st->t_total_us = qtimer_us() - t_all0;
    return AEE_SUCCESS;
}

static int handle_reset_kv(hexrt_llm_ctx_t *ctx) {
    if (!ctx->model_ready) return AEE_SUCCESS;
    const int is_kv_q8 = (ctx->cfg.flags & HEXRT_LLM_FLAG_KV_Q8_0) != 0;
    const size_t kv_bytes = is_kv_q8
        ? kv_cache_q8_total_bytes(ctx->cfg.n_kv_heads, ctx->cfg.max_seq, ctx->cfg.head_dim)
        : ((size_t)ctx->cfg.max_seq * ctx->cfg.n_kv_heads * ctx->cfg.head_dim * sizeof(uint16_t));
    for (uint32_t il = 0; il < ctx->cfg.n_layers; il++) {
        memset(ctx->layers[il].k_cache, 0, kv_bytes);
        memset(ctx->layers[il].v_cache, 0, kv_bytes);
    }
    return AEE_SUCCESS;
}

/* ============================================================================
 * Standalone HVX Operator Unit-Test Hook (HEXRT_LLM_METHOD_TEST_OP)
 * ============================================================================ */

__attribute__((noinline))
static int handle_test_op(hexrt_llm_ctx_t *ctx, remote_arg *pra) {
    /* in: [0]=params, [1]=in0, [2]=in1, [3]=in2; out: [4]=out0, [5]=stats */
    if (pra[0].buf.nLen < (int)sizeof(hexrt_llm_test_params_t)) return AEE_EBADPARM;
    if (pra[5].buf.nLen < (int)sizeof(hexrt_llm_test_stats_t))  return AEE_EBADPARM;

    const hexrt_llm_test_params_t *p = (const hexrt_llm_test_params_t *)pra[0].buf.pv;
    hexrt_llm_test_stats_t *st       = (hexrt_llm_test_stats_t *)pra[5].buf.pv;
    memset(st, 0, sizeof(*st));

    uint32_t nt = (p->n_threads >= 1 && p->n_threads <= ctx->pool.n_threads) ? p->n_threads : ctx->pool.n_threads;

    if (!ctx->power_voted) {
        dsp_power_up(ctx);
    }

    llm_pool_begin(&ctx->pool);
    uint64_t t0 = qtimer_us();
    int rc = AEE_SUCCESS;

    switch (p->opcode) {
    case HEXRT_LLM_TEST_RMSNORM: {
        uint32_t dim = p->arg0;
        if ((dim % 128u) != 0) { rc = AEE_EBADPARM; break; }
        float *x = (float *)memalign(128, dim * 4u);
        float *w = (float *)memalign(128, dim * 4u);
        float *y = (float *)memalign(128, dim * 4u);
        memcpy(x, pra[1].buf.pv, dim * 4u);
        memcpy(w, pra[2].buf.pv, dim * 4u);
        t0 = qtimer_us();
        hvx_rmsnorm_f32(x, w, y, dim, p->farg0);
        st->dsp_us = qtimer_us() - t0;
        memcpy(pra[4].buf.pv, y, dim * 4u);
        free(x); free(w); free(y);
        break;
    }
    case HEXRT_LLM_TEST_ROPE: {
        uint32_t n_heads = p->arg0, head_dim = p->arg1, neox = p->arg2;
        size_t xbytes = (size_t)n_heads * head_dim * 4u;
        float *x  = (float *)memalign(128, xbytes);
        float *cs = (float *)memalign(128, head_dim * 4u);
        memcpy(x,  pra[1].buf.pv, xbytes);
        memcpy(cs, pra[2].buf.pv, head_dim * 4u);
        t0 = qtimer_us();
        hvx_rope_heads_f32(x, cs, n_heads, head_dim, (int)neox);
        st->dsp_us = qtimer_us() - t0;
        memcpy(pra[4].buf.pv, x, xbytes);
        free(x); free(cs);
        break;
    }
    case HEXRT_LLM_TEST_RELU2_MUL:
    case HEXRT_LLM_TEST_SILU_MUL: {
        uint32_t dim = p->arg0;
        if ((dim % 128u) != 0) { rc = AEE_EBADPARM; break; }
        float *g = (float *)memalign(128, dim * 4u);
        float *u = (float *)memalign(128, dim * 4u);
        memcpy(g, pra[1].buf.pv, dim * 4u);
        memcpy(u, pra[2].buf.pv, dim * 4u);
        t0 = qtimer_us();
        ffn_act_job_t fj = { g, u, dim, (p->opcode == HEXRT_LLM_TEST_RELU2_MUL) ? 1 : 0 };
        llm_pool_run(&ctx->pool, hvx_ffn_act_mul_worker, &fj, nt);
        st->dsp_us = qtimer_us() - t0;
        memcpy(pra[4].buf.pv, g, dim * 4u);
        free(g); free(u);
        break;
    }
    case HEXRT_LLM_TEST_LUT_GEMV_F32: {
        /* in1=W_packed, in2=act_f32, in3=row_scales; out4=y_f32 (if add_residual, pre-filled) */
        uint32_t N = p->arg0, K = p->arg1;
        int add_res = (int)p->arg3;
        if ((N % 128u) != 0 || (K % 128u) != 0) { rc = AEE_EBADPARM; break; }
        size_t wb = (size_t)N * (K / 4u);
        uint8_t *W   = (uint8_t *)memalign(128, wb);
        float   *act = (float   *)memalign(128, K * 4u);
        float   *sc  = (float   *)memalign(128, N * 4u);
        float   *y   = (float   *)memalign(128, N * 4u);
        int8_t  *ai8 = (int8_t  *)memalign(128, K);
        int16_t *lut = (ctx->vtcm_ptr && ctx->vtcm_acquired >= (size_t)(K / 2u) * 128u)
                       ? (int16_t *)ctx->vtcm_ptr : (int16_t *)memalign(128, (size_t)(K / 2u) * 128u);
        memcpy(W,   pra[1].buf.pv, wb);
        memcpy(act, pra[2].buf.pv, K * 4u);
        memcpy(sc,  pra[3].buf.pv, N * 4u);
        if (add_res) {
            for (uint32_t i = 0; i < N; i++) y[i] = (float)((int)(i & 15u) - 7) * 0.25f;
        }

        uint64_t tl0 = qtimer_us();
        float act_s = hvx_quant_and_build_luts(&ctx->pool, act, lut, K, -1.0f, nt);
        uint64_t tl1 = qtimer_us();

        gemv_2b_job_t gj = { NULL, W, sc, NULL, lut, y, N, K, act_s, add_res };
        llm_pool_run(&ctx->pool, hvx_lut_gemv_2bit_f32_worker, &gj, nt);
        uint64_t tl2 = qtimer_us();

        st->aux_us = tl1 - tl0;
        st->dsp_us = tl2 - tl1;
        memcpy(pra[4].buf.pv, y, N * 4u);

        if (lut != (int16_t *)ctx->vtcm_ptr) free(lut);
        free(W); free(act); free(sc); free(y); free(ai8);
        break;
    }
    case HEXRT_LLM_TEST_Q8_GEMV_F32: {
        /* in1=W_q8, in2=act_f32, in3=row_scales; out4=y_f32 */
        uint32_t N = p->arg0, K = p->arg1;
        if ((N % 128u) != 0 || (K % 128u) != 0) { rc = AEE_EBADPARM; break; }
        size_t wb = (size_t)N * K;
        int8_t *W   = (int8_t *)memalign(128, wb);
        float  *act = (float  *)memalign(128, K * 4u);
        float  *sc  = (float  *)memalign(128, N * 4u);
        float  *y   = (float  *)memalign(128, N * 4u);
        int8_t *ai8 = (int8_t *)memalign(128, K);
        memcpy(W,   pra[1].buf.pv, wb);
        memcpy(act, pra[2].buf.pv, K * 4u);
        memcpy(sc,  pra[3].buf.pv, N * 4u);

        t0 = qtimer_us();
        float act_s = hvx_quant_act_i8(act, ai8, K, -1.0f);
        q8_gemv_job_t qj;
        qj.ctx = NULL; qj.W_q8 = W; qj.row_scales = sc; qj.act_i8 = ai8; qj.y_out = y;
        qj.N = N; qj.K = K; qj.row_base = 0; qj.act_scale = act_s;
        llm_pool_run(&ctx->pool, hvx_q8_gemv_f32_worker, &qj, nt);
        st->dsp_us = qtimer_us() - t0;

        memcpy(pra[4].buf.pv, y, N * 4u);
        free(W); free(act); free(sc); free(y); free(ai8);
        break;
    }
    case HEXRT_LLM_TEST_GQA_ATTN: {
        /* arg0=n_heads, arg1=n_kv_heads, arg2=head_dim, arg3=seq_len
         * in1=q[n_heads*head_dim], in2=k_seq[seq_len*kv_dim] f32, in3=v_seq[seq_len*kv_dim] f32; out4=attn_out */
        uint32_t nh = p->arg0, nkv = p->arg1, hd = p->arg2, sl = p->arg3;
        uint32_t qdim = nh * hd, kvdim = nkv * hd;
        float    *q   = (float    *)memalign(128, (size_t)qdim * 4u);
        float    *kf  = (float    *)memalign(128, (size_t)sl * kvdim * 4u);
        float    *vf  = (float    *)memalign(128, (size_t)sl * kvdim * 4u);
        uint16_t *kc  = (uint16_t *)memalign(128, (size_t)sl * kvdim * 2u);
        uint16_t *vc  = (uint16_t *)memalign(128, (size_t)sl * kvdim * 2u);
        float    *out = (float    *)memalign(128, (size_t)qdim * 4u);
        uint32_t s_stride = (sl + 63u) & ~63u;
        float    *sc  = (float    *)memalign(128, (size_t)MAX_WORKERS * 4u * s_stride * 4u);
        uint16_t *p16 = (uint16_t *)memalign(128, (size_t)MAX_WORKERS * 4u * s_stride * 2u);
        memcpy(q,  pra[1].buf.pv, (size_t)qdim * 4u);
        memcpy(kf, pra[2].buf.pv, (size_t)sl * kvdim * 4u);
        memcpy(vf, pra[3].buf.pv, (size_t)sl * kvdim * 4u);

        t0 = qtimer_us();
        for (uint32_t t = 0; t < sl; t++) {
            hvx_store_kv_f16(kf + (size_t)t * kvdim, vf + (size_t)t * kvdim, kc, vc, t, sl, nkv, hd);
        }
        gqa_attn_job_t aj = { NULL, q, kc, vc, out, sc, p16, nh, nkv, hd, sl, sl, fast_rsqrtf((float)hd) };
        llm_pool_run(&ctx->pool, hvx_gqa_attn_worker, &aj, nt);
        st->dsp_us = qtimer_us() - t0;

        memcpy(pra[4].buf.pv, out, (size_t)qdim * 4u);
        free(q); free(kf); free(vf); free(kc); free(vc); free(out); free(sc); free(p16);
        break;
    }
    case HEXRT_LLM_TEST_GQA_ATTN_Q8: {
        /* arg0=n_heads, arg1=n_kv_heads, arg2=head_dim, arg3=seq_len
         * in1=q[n_heads*head_dim], in2=k_seq[seq_len*kv_dim] f32, in3=v_seq[seq_len*kv_dim] f32; out4=attn_out */
        uint32_t nh = p->arg0, nkv = p->arg1, hd = p->arg2, sl = p->arg3;
        if (nh == 0 || nkv == 0 || (nh % nkv) != 0 || hd == 0 || (hd % 64u) != 0 || hd > 256u || sl == 0) {
            rc = AEE_EBADPARM;
            break;
        }
        uint32_t qdim = nh * hd, kvdim = nkv * hd;
        size_t kv_bytes = kv_cache_q8_total_bytes(nkv, sl, hd);
        float   *q   = (float   *)memalign(128, (size_t)qdim * 4u);
        float   *kf  = (float   *)memalign(128, (size_t)sl * kvdim * 4u);
        float   *vf  = (float   *)memalign(128, (size_t)sl * kvdim * 4u);
        uint8_t *kc  = (uint8_t *)memalign(128, kv_bytes);
        uint8_t *vc  = (uint8_t *)memalign(128, kv_bytes);
        float   *out = (float   *)memalign(128, (size_t)qdim * 4u);
        uint32_t s_stride = (sl + 63u) & ~63u;
        float   *sc  = (float   *)memalign(128, (size_t)MAX_WORKERS * 4u * s_stride * 4u);
        if (!q || !kf || !vf || !kc || !vc || !out || !sc) {
            free(q); free(kf); free(vf); free(kc); free(vc); free(out); free(sc);
            rc = AEE_ENOMEMORY;
            break;
        }
        memcpy(q,  pra[1].buf.pv, (size_t)qdim * 4u);
        memcpy(kf, pra[2].buf.pv, (size_t)sl * kvdim * 4u);
        memcpy(vf, pra[3].buf.pv, (size_t)sl * kvdim * 4u);

        t0 = qtimer_us();
        for (uint32_t t = 0; t < sl; t++) {
            hvx_store_kv_q8(kf + (size_t)t * kvdim, vf + (size_t)t * kvdim, kc, vc, t, sl, nkv, hd);
        }
        gqa_attn_q8_job_t aj = { NULL, q, kc, vc, out, sc, nh, nkv, hd, sl, sl, fast_rsqrtf((float)hd) };
        llm_pool_run(&ctx->pool, hvx_gqa_attn_q8_worker, &aj, nt);
        st->dsp_us = qtimer_us() - t0;

        memcpy(pra[4].buf.pv, out, (size_t)qdim * 4u);
        free(q); free(kf); free(vf); free(kc); free(vc); free(out); free(sc);
        break;
    }
    case HEXRT_LLM_TEST_Q4_GEMV_F32: {
        /* arg0=N (%128==0), arg1=K (%128==0), arg3=add_residual
         * in1=W_q4_0_hvx128 [(N/128)*(K/32)*2560B], in2=act_f32[K], in3=optional init y_f32[N]; out4=y_f32[N] */
        uint32_t N = p->arg0, K = p->arg1, add_res = p->arg3;
        if ((N % 128u) != 0 || (K % 128u) != 0) { rc = AEE_EBADPARM; break; }
        size_t wb = (size_t)(N / 128u) * (K / 32u) * Q4_TILE_BYTES;
        uint8_t *W    = (uint8_t *)memalign(128, wb);
        float   *act  = (float   *)memalign(128, (size_t)K * 4u);
        float   *y    = (float   *)memalign(128, (size_t)N * 4u);
        int8_t  *ai8  = (int8_t  *)memalign(128, K);
        float   *asc  = (float   *)memalign(128, (size_t)(K / 32u) * 4u);
        int32_t *az   = (int32_t *)memalign(128, (size_t)(K / 32u) * 4u);
        memcpy(W,   pra[1].buf.pv, wb);
        memcpy(act, pra[2].buf.pv, (size_t)K * 4u);
        if (add_res && (size_t)pra[3].buf.nLen >= (size_t)N * 4u) {
            memcpy(y, pra[3].buf.pv, (size_t)N * 4u);
        } else {
            memset(y, 0, (size_t)N * 4u);
        }

        t0 = qtimer_us();
        fused_q4_gemv_job_t qj;
        qj.ctx = NULL; qj.x_f32 = act; qj.act_i8 = ai8; qj.act_scales = asc; qj.neg8_sum = az;
        qj.n_projs = 1;
        qj.W[0] = W; qj.bias[0] = NULL; qj.y_out[0] = y; qj.n_blocks[0] = N / 128u;
        qj.K = K; qj.add_residual = (int)add_res; qj.quant_us = 0;
        inline_barrier_init(&qj.bar);
        llm_pool_run(&ctx->pool, hvx_fused_q4_gemv_worker, &qj, nt);
        st->dsp_us = qtimer_us() - t0;
        st->aux_us = qj.quant_us;

        memcpy(pra[4].buf.pv, y, (size_t)N * 4u);
        free(W); free(act); free(y); free(ai8); free(asc); free(az);
        break;
    }
    default:
        rc = AEE_EUNSUPPORTED;
        break;
    }

    llm_pool_end(&ctx->pool);
    return rc;
}

/* ============================================================================
 * Exported FastRPC Handle Dispatcher
 * ============================================================================ */

__attribute__((visibility("default")))
const char hexrt_llm_skel_handle_invoke_qaic_version[] = "qaic_version: 1.0.0";

#ifndef HEXRT_LLM_SKEL_SONAME
#define HEXRT_LLM_SKEL_SONAME "libhexrt_llm_skel.so"
#endif

__attribute__((visibility("default")))
const char hexrt_llm_skel_handle_invoke_uri[] = "file:///" HEXRT_LLM_SKEL_SONAME "?hexrt_llm_skel_handle_invoke&_modver=1.0";

__attribute__((visibility("default")))
int hexrt_llm_skel_handle_invoke(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {
    uint32_t method = REMOTE_SCALARS_METHOD(_sc);
    hexrt_llm_ctx_t *ctx = (hexrt_llm_ctx_t *)(uintptr_t)_h;
    switch (method) {
    case HEXRT_LLM_METHOD_OPEN:           return handle_open(_pra);
    case HEXRT_LLM_METHOD_CLOSE:          return handle_close(_h);
    case HEXRT_LLM_METHOD_HWINFO:         return handle_hwinfo(ctx, _pra);
    case HEXRT_LLM_METHOD_MAP_BANK:       return handle_map_bank(ctx, _pra);
    case HEXRT_LLM_METHOD_UNMAP_BANK:     return handle_unmap_bank(ctx, _pra);
    case HEXRT_LLM_METHOD_INIT_MODEL:     return handle_init_model(ctx, _pra);
    case HEXRT_LLM_METHOD_FORWARD_TOKENS: return handle_forward_tokens(ctx, _pra);
    case HEXRT_LLM_METHOD_RESET_KV:       return handle_reset_kv(ctx);
    case HEXRT_LLM_METHOD_TEST_OP:        return handle_test_op(ctx, _pra);
    case HEXRT_LLM_METHOD_SET_POWER:      return handle_set_power(ctx, _pra);
    default:                              return AEE_EUNSUPPORTED;
    }
}
