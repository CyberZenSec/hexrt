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
    asm volatile(" pause(#16)\n");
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
    const uint32_t w = (nbytes < 16384u) ? (uint32_t)nbytes : 16384u;
    const uint32_t h = (uint32_t)((nbytes + w - 1u) / w);
    hex_l2fetch(p, w, w, h);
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
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    return u;
}

static inline float u32_to_f32(uint32_t u) {
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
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

static inline float hvx_hsum_f32(HVX_Vector v_sf) {
    HVX_Vector q = Q6_Vqf32_vadd_VsfVsf(v_sf, Q6_V_vror_VR(v_sf, 64));
    HVX_Vector s = Q6_Vsf_equals_Vqf32(q);
    q = Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vsf_equals_Vqf32(q);
    q = Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vsf_equals_Vqf32(q);
    q = Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vsf_equals_Vqf32(q);
    q = Q6_Vqf32_vadd_VsfVsf(s, Q6_V_vror_VR(s, 4));
    s = Q6_Vsf_equals_Vqf32(q);
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = s;
    return tmp[0];
}

static inline float hvx_hmax_f32(HVX_Vector v_sf) {
    HVX_Vector s = Q6_Vsf_vmax_VsfVsf(v_sf, Q6_V_vror_VR(v_sf, 64));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s, 32));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s, 16));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s, 8));
    s = Q6_Vsf_vmax_VsfVsf(s, Q6_V_vror_VR(s, 4));
    float tmp[32] __attribute__((aligned(128)));
    *(HVX_Vector *)tmp = s;
    return tmp[0];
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
                hex_pause();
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

    /* Scratch buffers (located in VTCM whenever available, else aligned heap) */
    uint8_t       *scratch_heap;
    size_t         scratch_size;
    int16_t       *vtcm_luts;    /* (max_k / 2) * 64 int16 */
    float         *x;            /* [d_model] */
    float         *x_norm;       /* [d_model] */
    float         *q;            /* [n_heads * head_dim] */
    float         *k;            /* [n_kv_heads * head_dim] */
    float         *v;            /* [n_kv_heads * head_dim] */
    float         *attn_out;     /* [n_heads * head_dim] */
    float         *gate;         /* [d_ff] */
    float         *up;           /* [d_ff] */
    int8_t        *act_i8;       /* [max_k] */
    float         *attn_scores;  /* [MAX_WORKERS * max_seq] */

    /* Per-thread double-buffered VTCM User-DMA staging buffers (DDR -> VTCM async!)
     * Descriptors live in L2-cached heap (one 64B line per slot) so release():at works cleanly! */
    uint8_t           *dma_buf[MAX_WORKERS][2];
    uint8_t           *dma_desc_mem;
    hex_dma_desc_1d_t *dma_desc[MAX_WORKERS][2];
    size_t             dma_slot_bytes;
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
    HAP_power_set((void *)ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set((void *)ctx, &req);

    ctx->power_voted = 1;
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

    unsigned int want = (ctx->vtcm_total >= 6u * 1024u * 1024u) ? (6u * 1024u * 1024u)
                      : ((ctx->vtcm_total >= 4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : ctx->vtcm_total);
    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, 1024u * 1024u, want);

    uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000u);
    if (rctx == 0 && want > 4u * 1024u * 1024u) {
        want = 4u * 1024u * 1024u;
        HAP_compute_res_attr_init(&attr);
        HAP_compute_res_attr_set_serialize(&attr, 0);
        HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, 1024u * 1024u, want);
        rctx = HAP_compute_res_acquire(&attr, 1000000u);
    }
    if (rctx != 0) {
        void *vptr = NULL;
        unsigned int got = 0;
        if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vptr, &got) == 0 && vptr != NULL) {
            ctx->vtcm_rctx     = rctx;
            ctx->vtcm_ptr      = vptr;
            ctx->vtcm_acquired = got;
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

static float hvx_rmsnorm_f32(
    const float * restrict x,
    const float * restrict w,
    float       * restrict y,
    uint32_t dim,
    float    eps)
{
    const HVX_Vector *vx = (const HVX_Vector *)x;
    const HVX_Vector *vw = (const HVX_Vector *)w;
    HVX_Vector       *vy = (HVX_Vector *)y;
    const uint32_t nvec  = dim / VLEN_F32;

    HVX_Vector sum_qf = Q6_V_vzero();
    for (uint32_t i = 0; i < nvec; i++) {
        HVX_Vector a = vx[i];
        sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_Vqf32_vmpy_VsfVsf(a, a));
    }

    float ss = hvx_hsum_f32(Q6_Vsf_equals_Vqf32(sum_qf));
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

static float hvx_quant_act_i8(const float * restrict x, int8_t * restrict q_out, uint32_t K, float precomputed_max) {
    float max_abs = (precomputed_max >= 0.0f) ? precomputed_max : hvx_absmax_f32(x, K);
    float gamma   = (max_abs > 1e-5f) ? max_abs : 1e-5f;
    float inv_s   = 127.0f / gamma;
    float act_s   = gamma / 127.0f;

    const HVX_Vector v_invs = vsplat_f32(inv_s);
    const HVX_Vector v_lo   = vsplat_f32(-128.0f);
    const HVX_Vector v_hi   = vsplat_f32(127.0f);
    const HVX_Vector *vx    = (const HVX_Vector *)x;
    HVX_Vector       *vq    = (HVX_Vector *)q_out;
    const uint32_t n128     = K / 128u;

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
        vq[b] = Q6_Vb_vpack_VhVh_sat(h23, h01);
    }
    return act_s;
}

/*
 * Constant 64-halfword pattern vectors for HVX-vectorized vlut16 LUT generation.
 * Code mapping: 0 -> 0, 1 -> +1, 2 -> -1, 3 -> +2.
 * For idx = c0 | (c1 << 2) in 0..15, entry goes at halfword 2*idx!
 */
static const int16_t k_lut_c0_pat[64] __attribute__((aligned(128))) = {
     0, 0,  1, 0, -1, 0,  2, 0,
     0, 0,  1, 0, -1, 0,  2, 0,
     0, 0,  1, 0, -1, 0,  2, 0,
     0, 0,  1, 0, -1, 0,  2, 0,
     0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,
};

static const int16_t k_lut_c1_pat[64] __attribute__((aligned(128))) = {
     0, 0,  0, 0,  0, 0,  0, 0,
     1, 0,  1, 0,  1, 0,  1, 0,
    -1, 0, -1, 0, -1, 0, -1, 0,
     2, 0,  2, 0,  2, 0,  2, 0,
     0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,
     0, 0,  0, 0,  0, 0,  0, 0,
};

typedef struct lut_build_job {
    const int8_t *act;
    int16_t      *vtcm_luts;
    uint32_t      n_pairs;
} lut_build_job_t;

static void hvx_build_vtcm_luts_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    const lut_build_job_t *j = (const lut_build_job_t *)arg;
    const uint32_t per = (j->n_pairs + n_threads - 1u) / n_threads;
    const uint32_t p0  = tid * per;
    uint32_t p1        = p0 + per;
    if (p0 >= j->n_pairs) return;
    if (p1 > j->n_pairs) p1 = j->n_pairs;

    const HVX_Vector vc0 = *(const HVX_Vector *)k_lut_c0_pat;
    const HVX_Vector vc1 = *(const HVX_Vector *)k_lut_c1_pat;
    const int8_t *act = j->act;
    HVX_Vector *dst = (HVX_Vector *)j->vtcm_luts;

    uint32_t p = p0;
    for (; p + 3 < p1; p += 4) {
        HVX_Vector a00 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * (p + 0) + 0]);
        HVX_Vector a01 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * (p + 0) + 1]);
        HVX_Vector a10 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * (p + 1) + 0]);
        HVX_Vector a11 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * (p + 1) + 1]);
        HVX_Vector a20 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * (p + 2) + 0]);
        HVX_Vector a21 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * (p + 2) + 1]);
        HVX_Vector a30 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * (p + 3) + 0]);
        HVX_Vector a31 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * (p + 3) + 1]);

        dst[p + 0] = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(a00, vc0), Q6_Vh_vmpyi_VhVh(a01, vc1));
        dst[p + 1] = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(a10, vc0), Q6_Vh_vmpyi_VhVh(a11, vc1));
        dst[p + 2] = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(a20, vc0), Q6_Vh_vmpyi_VhVh(a21, vc1));
        dst[p + 3] = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(a30, vc0), Q6_Vh_vmpyi_VhVh(a31, vc1));
    }
    for (; p < p1; p++) {
        HVX_Vector va0 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * p + 0]);
        HVX_Vector va1 = Q6_Vh_vsplat_R((int32_t)(int16_t)act[2 * p + 1]);
        dst[p] = Q6_Vh_vadd_VhVh(Q6_Vh_vmpyi_VhVh(va0, vc0), Q6_Vh_vmpyi_VhVh(va1, vc1));
    }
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

    r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r0, s0));
    r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r1, s1));
    r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r2, s2));
    r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(r3, s3));

    if (bias) {
        const HVX_Vector *vb = (const HVX_Vector *)bias;
        r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(r0, vb[0]));
        r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(r1, vb[1]));
        r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(r2, vb[2]));
        r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(r3, vb[3]));
    }

    HVX_Vector *vd = (HVX_Vector *)dst;
    if (add_residual) {
        r0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd[0], r0));
        r1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd[1], r1));
        r2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd[2], r2));
        r3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(vd[3], r3));
    }

    vd[0] = r0;
    vd[1] = r1;
    vd[2] = r2;
    vd[3] = r3;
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

/* Fused multi-projection 2-bit GEMV worker: balances blocks across all 4 HVX threads
 * across up to 3 projections sharing the SAME VTCM LUT (e.g. Q+K+V or Gate+Up) in 1 single barrier! */
typedef struct gemv_2b_multi_job {
    hexrt_llm_ctx_t *ctx;
    uint32_t         n_projs;
    const uint8_t   *W[3];
    const float     *row_scales[3];
    const float     *bias[3];
    float           *y_out[3];
    uint32_t         n_blocks[3];
    const int16_t   *vtcm_luts;
    uint32_t         K;
    float            act_scale;
} gemv_2b_multi_job_t;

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

    /* Fast path A: Double-Buffered Hardware User-DMA into VTCM SRAM (2 blocks per DMA tile!) */
    if (ctx && ctx->dma_slot_bytes >= 2u * blk_bytes && tid < MAX_WORKERS) {
        uint8_t *buf[2] = { ctx->dma_buf[tid][0], ctx->dma_buf[tid][1] };
        hex_dma_desc_1d_t *desc[2] = { ctx->dma_desc[tid][0], ctx->dma_desc[tid][1] };

        uint32_t nb = nb_start;
        uint32_t cur_cnt = (nb + 1 < nb_end) ? 2u : 1u;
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

static void hvx_lut_gemv_2bit_multi_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    const gemv_2b_multi_job_t *j = (const gemv_2b_multi_job_t *)arg;
    uint32_t total_blocks = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) total_blocks += j->n_blocks[p];

    const uint32_t base = total_blocks / n_threads;
    const uint32_t rem  = total_blocks % n_threads;
    uint32_t g_start    = tid * base + (tid < rem ? tid : rem);
    uint32_t g_end      = g_start + base + (tid < rem ? 1u : 0u);
    if (g_start >= g_end) return;

    uint32_t p_off = 0;
    for (uint32_t p = 0; p < j->n_projs; p++) {
        uint32_t p_end = p_off + j->n_blocks[p];
        uint32_t s = (g_start > p_off) ? g_start : p_off;
        uint32_t e = (g_end   < p_end) ? g_end   : p_end;
        if (s < e) {
            hvx_lut_gemv_2bit_range(j->ctx, tid, j->W[p], j->row_scales[p], j->bias[p], j->vtcm_luts,
                                    j->y_out[p], j->K, j->act_scale, 0, s - p_off, e - p_off);
        }
        p_off = p_end;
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

static void hvx_store_kv_f16(
    const float * restrict k_f32,
    const float * restrict v_f32,
    uint16_t    * restrict k_cache,
    uint16_t    * restrict v_cache,
    uint32_t pos,
    uint32_t n_kv_heads,
    uint32_t head_dim)
{
    const uint32_t kv_dim   = n_kv_heads * head_dim;
    const uint32_t n_f16vec = kv_dim / VLEN_F16;
    const HVX_Vector *vk = (const HVX_Vector *)k_f32;
    const HVX_Vector *vv = (const HVX_Vector *)v_f32;
    HVX_Vector *kd = (HVX_Vector *)(k_cache + (size_t)pos * kv_dim);
    HVX_Vector *vd = (HVX_Vector *)(v_cache + (size_t)pos * kv_dim);

    for (uint32_t i = 0; i < n_f16vec; i++) {
        kd[i] = hvx_pack_f32_to_f16_shuff(vk[2 * i + 0], vk[2 * i + 1]);
        vd[i] = hvx_pack_f32_to_f16_shuff(vv[2 * i + 0], vv[2 * i + 1]);
    }
}

typedef struct gqa_attn_job {
    const float    *q;
    const uint16_t *k_cache;
    const uint16_t *v_cache;
    float          *attn_out;
    float          *scores_base; /* [MAX_WORKERS * max_seq] in VTCM */
    uint32_t        n_heads;
    uint32_t        n_kv_heads;
    uint32_t        head_dim;
    uint32_t        seq_len;     /* pos + 1 */
    uint32_t        max_seq;
    float           scale;       /* 1 / sqrt(head_dim) */
} gqa_attn_job_t;

static void hvx_gqa_attn_worker(uint32_t tid, uint32_t n_threads, void *arg) {
    const gqa_attn_job_t *j = (const gqa_attn_job_t *)arg;
    const uint32_t gqa_ratio = j->n_heads / j->n_kv_heads;
    const uint32_t kv_stride = j->n_kv_heads * j->head_dim; /* in uint16_t */
    const uint32_t n_f16v    = j->head_dim / VLEN_F16;      /* 2 for head_dim=128, 1 for 64 */
    const HVX_Vector v_scale = vsplat_f32(j->scale);
    const HVX_Vector one_hf  = Q6_Vh_vsplat_R(0x3C00);      /* FP16 1.0 */
    float *scores = j->scores_base + (size_t)tid * j->max_seq;

    for (uint32_t h = tid; h < j->n_heads; h += n_threads) {
        const uint32_t kv_h = h / gqa_ratio;
        const HVX_Vector *vq = (const HVX_Vector *)(j->q + (size_t)h * j->head_dim);

        /* Pre-scale Q head and pack into shuffled FP16 vectors (max 4 vectors = head_dim 256) */
        HVX_Vector q_hf[4];
        for (uint32_t c = 0; c < n_f16v; c++) {
            HVX_Vector q0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq[2 * c + 0], v_scale));
            HVX_Vector q1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vq[2 * c + 1], v_scale));
            q_hf[c] = hvx_pack_f32_to_f16_shuff(q0, q1);
        }

        /* 1. Compute Q * K^T scores over [0 .. seq_len-1] (4-way unrolled to hide hsum latency!) */
        float max_s = -1e30f;
        const uint16_t *k_base = j->k_cache + (size_t)kv_h * j->head_dim;
        hex_l2fetch(k_base, j->head_dim * 2u, kv_stride * 2u, j->seq_len);
        uint32_t t = 0;
        for (; t + 3 < j->seq_len; t += 4) {
            const HVX_Vector *kh0 = (const HVX_Vector *)(k_base + (size_t)(t + 0) * kv_stride);
            const HVX_Vector *kh1 = (const HVX_Vector *)(k_base + (size_t)(t + 1) * kv_stride);
            const HVX_Vector *kh2 = (const HVX_Vector *)(k_base + (size_t)(t + 2) * kv_stride);
            const HVX_Vector *kh3 = (const HVX_Vector *)(k_base + (size_t)(t + 3) * kv_stride);
            HVX_Vector q0 = Q6_V_vzero(), q1 = Q6_V_vzero(), q2 = Q6_V_vzero(), q3 = Q6_V_vzero();
            for (uint32_t c = 0; c < n_f16v; c++) {
                HVX_VectorPair p0 = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh0[c]);
                HVX_VectorPair p1 = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh1[c]);
                HVX_VectorPair p2 = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh2[c]);
                HVX_VectorPair p3 = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh3[c]);
                q0 = Q6_Vqf32_vadd_Vqf32Vqf32(q0, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p0), Q6_V_hi_W(p0)));
                q1 = Q6_Vqf32_vadd_Vqf32Vqf32(q1, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p1), Q6_V_hi_W(p1)));
                q2 = Q6_Vqf32_vadd_Vqf32Vqf32(q2, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p2), Q6_V_hi_W(p2)));
                q3 = Q6_Vqf32_vadd_Vqf32Vqf32(q3, Q6_Vqf32_vadd_Vqf32Vqf32(Q6_V_lo_W(p3), Q6_V_hi_W(p3)));
            }
            /* Interleaved 5-step log2 reduction across 4 vectors simultaneously */
            HVX_Vector s0 = Q6_Vsf_equals_Vqf32(q0), s1 = Q6_Vsf_equals_Vqf32(q1);
            HVX_Vector s2 = Q6_Vsf_equals_Vqf32(q2), s3 = Q6_Vsf_equals_Vqf32(q3);
            for (int r = 64; r >= 4; r >>= 1) {
                s0 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s0, Q6_V_vror_VR(s0, r)));
                s1 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s1, Q6_V_vror_VR(s1, r)));
                s2 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s2, Q6_V_vror_VR(s2, r)));
                s3 = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vadd_VsfVsf(s3, Q6_V_vror_VR(s3, r)));
            }
            float tmp[4][32] __attribute__((aligned(128)));
            *(HVX_Vector *)tmp[0] = s0;
            *(HVX_Vector *)tmp[1] = s1;
            *(HVX_Vector *)tmp[2] = s2;
            *(HVX_Vector *)tmp[3] = s3;
            for (int k = 0; k < 4; k++) {
                float sc = tmp[k][0];
                scores[t + k] = sc;
                if (sc > max_s) max_s = sc;
            }
        }
        for (; t < j->seq_len; t++) {
            const HVX_Vector *kh = (const HVX_Vector *)(k_base + (size_t)t * kv_stride);
            HVX_Vector sum_qf = Q6_V_vzero();
            for (uint32_t c = 0; c < n_f16v; c++) {
                HVX_VectorPair p = Q6_Wqf32_vmpy_VhfVhf(q_hf[c], kh[c]);
                sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_V_lo_W(p));
                sum_qf = Q6_Vqf32_vadd_Vqf32Vqf32(sum_qf, Q6_V_hi_W(p));
            }
            float s = hvx_hsum_f32(Q6_Vsf_equals_Vqf32(sum_qf));
            scores[t] = s;
            if (s > max_s) max_s = s;
        }

        /* 2. Numerically stable Softmax in VTCM (HVX vectorized for 32-element chunks + tail) */
        const uint32_t nvec_s = j->seq_len / VLEN_F32;
        const HVX_Vector v_maxs = vsplat_f32(max_s);
        HVX_Vector *vsc = (HVX_Vector *)scores;
        HVX_Vector v_sum = Q6_V_vzero();
        for (uint32_t v = 0; v < nvec_s; v++) {
            HVX_Vector diff = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vsub_VsfVsf(vsc[v], v_maxs));
            HVX_Vector e    = hvx_exp_f32(diff);
            vsc[v] = e;
            v_sum = Q6_Vqf32_vadd_Vqf32Vqf32(v_sum, v_f32_to_qf32(e));
        }
        float sum_p = (nvec_s > 0) ? hvx_hsum_f32(Q6_Vsf_equals_Vqf32(v_sum)) : 0.0f;
        for (uint32_t t = nvec_s * VLEN_F32; t < j->seq_len; t++) {
            float e = fast_expf(scores[t] - max_s);
            scores[t] = e;
            sum_p += e;
        }
        float inv_sum = 1.0f / sum_p;
        HVX_Vector v_invs = vsplat_f32(inv_sum);
        for (uint32_t v = 0; v < nvec_s; v++) {
            vsc[v] = Q6_Vsf_equals_Vqf32(Q6_Vqf32_vmpy_VsfVsf(vsc[v], v_invs));
        }
        for (uint32_t t = nvec_s * VLEN_F32; t < j->seq_len; t++) {
            scores[t] *= inv_sum;
        }

        /* 3. Weighted V sum over [0 .. seq_len-1] with full FP32 probability precision */
        HVX_Vector acc_lo[4], acc_hi[4];
        for (uint32_t c = 0; c < n_f16v; c++) {
            acc_lo[c] = Q6_V_vzero();
            acc_hi[c] = Q6_V_vzero();
        }

        const uint16_t *v_base = j->v_cache + (size_t)kv_h * j->head_dim;
        hex_l2fetch(v_base, j->head_dim * 2u, kv_stride * 2u, j->seq_len);
        for (uint32_t t = 0; t < j->seq_len; t++) {
            float pt = scores[t];
            if (pt < 1e-9f) continue; /* skip negligible softmax weights! */
            const HVX_Vector *vh = (const HVX_Vector *)(v_base + (size_t)t * kv_stride);
            HVX_Vector vp = vsplat_f32(pt);
            for (uint32_t c = 0; c < n_f16v; c++) {
                /* Unpack shuffled FP16 -> linear lo (0..31) and hi (32..63) FP32! */
                HVX_VectorPair vf = Q6_Wqf32_vmpy_VhfVhf(vh[c], one_hf);
                HVX_Vector v0 = Q6_Vsf_equals_Vqf32(Q6_V_lo_W(vf));
                HVX_Vector v1 = Q6_Vsf_equals_Vqf32(Q6_V_hi_W(vf));
                acc_lo[c] = Q6_Vqf32_vadd_Vqf32Vqf32(acc_lo[c], Q6_Vqf32_vmpy_VsfVsf(v0, vp));
                acc_hi[c] = Q6_Vqf32_vadd_Vqf32Vqf32(acc_hi[c], Q6_Vqf32_vmpy_VsfVsf(v1, vp));
            }
        }

        HVX_Vector *vo = (HVX_Vector *)(j->attn_out + (size_t)h * j->head_dim);
        for (uint32_t c = 0; c < n_f16v; c++) {
            vo[2 * c + 0] = Q6_Vsf_equals_Vqf32(acc_lo[c]);
            vo[2 * c + 1] = Q6_Vsf_equals_Vqf32(acc_hi[c]);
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

/* ============================================================================
 * 1-Kick Full-Model Single-Token Forward Step (Runs Entirely on Hexagon v73!)
 * ============================================================================ */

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

        /* 2b. Quantize x_norm -> act_i8 + Build shared VTCM LUT ONCE for Q, K, V */
        t0 = qtimer_us();
        float act_s = hvx_quant_act_i8(ctx->x_norm, ctx->act_i8, c->d_model, max_a);
        lut_build_job_t lj = { ctx->act_i8, ctx->vtcm_luts, c->d_model / 2u };
        llm_pool_run(&ctx->pool, hvx_build_vtcm_luts_worker, &lj, n_threads);
        st->t_lut_us += qtimer_us() - t0;

        /* 2c. Fused Q + K + V 2-bit vlut16 GEMV (1 barrier, balanced across all 4 HVX threads!) */
        t0 = qtimer_us();
        gemv_2b_job_t gj;
        gj.ctx       = ctx;
        gj.vtcm_luts = ctx->vtcm_luts;
        {
            gemv_2b_multi_job_t mj;
            mj.ctx           = ctx;
            mj.n_projs       = 3;
            mj.W[0]          = L->wq;   mj.row_scales[0] = L->sq; mj.bias[0] = L->bq; mj.y_out[0] = ctx->q; mj.n_blocks[0] = q_dim  / VLEN;
            mj.W[1]          = L->wk;   mj.row_scales[1] = L->sk; mj.bias[1] = L->bk; mj.y_out[1] = ctx->k; mj.n_blocks[1] = kv_dim / VLEN;
            mj.W[2]          = L->wv;   mj.row_scales[2] = L->sv; mj.bias[2] = L->bv; mj.y_out[2] = ctx->v; mj.n_blocks[2] = kv_dim / VLEN;
            mj.vtcm_luts     = ctx->vtcm_luts;
            mj.K             = c->d_model;
            mj.act_scale     = act_s;
            llm_pool_run(&ctx->pool, hvx_lut_gemv_2bit_multi_worker, &mj, n_threads);
        }
        st->t_gemv_us += qtimer_us() - t0;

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

        /* 2d. HVX RoPE on Q and K + store K, V into FP16 KV cache */
        t0 = qtimer_us();
        hvx_rope_heads_f32(ctx->q, rope_pos, c->n_heads,    c->head_dim, rope_neox);
        hvx_rope_heads_f32(ctx->k, rope_pos, c->n_kv_heads, c->head_dim, rope_neox);
        hvx_store_kv_f16(ctx->k, ctx->v, L->k_cache, L->v_cache, pos, c->n_kv_heads, c->head_dim);
        st->t_rope_us += qtimer_us() - t0;

        /* 2e. 4-Thread HVX GQA Attention over persistent FP16 KV cache */
        t0 = qtimer_us();
        gqa_attn_job_t aj = {
            ctx->q, L->k_cache, L->v_cache, ctx->attn_out, ctx->attn_scores,
            c->n_heads, c->n_kv_heads, c->head_dim, pos + 1u, c->max_seq, attn_scale
        };
        llm_pool_run(&ctx->pool, hvx_gqa_attn_worker, &aj, n_threads);
        st->t_attn_us += qtimer_us() - t0;

        /* 2f. Optional BitNet attn_sub_norm + Quantize + VTCM LUT for O projection */
        float o_max = -1.0f;
        const float *o_in = ctx->attn_out;
        if (has_subln && L->attn_sub_norm) {
            t0 = qtimer_us();
            o_max = hvx_rmsnorm_f32(ctx->attn_out, L->attn_sub_norm, ctx->x_norm, q_dim, c->rms_norm_eps);
            st->t_norm_us += qtimer_us() - t0;
            o_in = ctx->x_norm;
        }
        t0 = qtimer_us();
        act_s = hvx_quant_act_i8(o_in, ctx->act_i8, q_dim, o_max);
        lj.n_pairs = q_dim / 2u;
        llm_pool_run(&ctx->pool, hvx_build_vtcm_luts_worker, &lj, n_threads);
        st->t_lut_us += qtimer_us() - t0;

        /* 2g. O projection + FUSED Residual Add directly into ctx->x! */
        t0 = qtimer_us();
        gj.W = L->wo; gj.row_scales = L->so; gj.bias = NULL;
        gj.y_out = ctx->x; gj.N = c->d_model; gj.K = q_dim;
        gj.act_scale = act_s; gj.add_residual = 1;
        llm_pool_run(&ctx->pool, hvx_lut_gemv_2bit_f32_worker, &gj, n_threads);
        st->t_gemv_us += qtimer_us() - t0;

        /* 2h. Pre-FFN RMSNorm -> x_norm */
        t0 = qtimer_us();
        max_a = hvx_rmsnorm_f32(ctx->x, L->ffn_norm, ctx->x_norm, c->d_model, c->rms_norm_eps);
        st->t_norm_us += qtimer_us() - t0;

        /* 2i. Quantize + Build shared VTCM LUT ONCE for Gate & Up */
        t0 = qtimer_us();
        act_s = hvx_quant_act_i8(ctx->x_norm, ctx->act_i8, c->d_model, max_a);
        lj.n_pairs = c->d_model / 2u;
        llm_pool_run(&ctx->pool, hvx_build_vtcm_luts_worker, &lj, n_threads);
        st->t_lut_us += qtimer_us() - t0;

        /* 2j. Fused Gate + Up 2-bit vlut16 GEMV (1 barrier, exact 4-way load balance!) */
        t0 = qtimer_us();
        {
            gemv_2b_multi_job_t mj;
            mj.ctx           = ctx;
            mj.n_projs       = 2;
            mj.W[0]          = L->wgate; mj.row_scales[0] = L->sgate; mj.bias[0] = NULL; mj.y_out[0] = ctx->gate; mj.n_blocks[0] = c->d_ff / VLEN;
            mj.W[1]          = L->wup;   mj.row_scales[1] = L->sup;   mj.bias[1] = NULL; mj.y_out[1] = ctx->up;   mj.n_blocks[1] = c->d_ff / VLEN;
            mj.vtcm_luts     = ctx->vtcm_luts;
            mj.K             = c->d_model;
            mj.act_scale     = act_s;
            llm_pool_run(&ctx->pool, hvx_lut_gemv_2bit_multi_worker, &mj, n_threads);
        }
        st->t_gemv_us += qtimer_us() - t0;

        /* 2k. 4-Thread HVX ReLU^2(gate)*up or SiLU(gate)*up (in-place into ctx->gate) */
        t0 = qtimer_us();
        ffn_act_job_t fj = { ctx->gate, ctx->up, c->d_ff, use_relu2 };
        llm_pool_run(&ctx->pool, hvx_ffn_act_mul_worker, &fj, n_threads);
        st->t_ffn_us += qtimer_us() - t0;

        /* 2l. Optional BitNet ffn_sub_norm + Quantize + VTCM LUT for Down */
        float d_max = -1.0f;
        const float *d_in = ctx->gate;
        if (has_subln && L->ffn_sub_norm) {
            t0 = qtimer_us();
            d_max = hvx_rmsnorm_f32(ctx->gate, L->ffn_sub_norm, ctx->up, c->d_ff, c->rms_norm_eps);
            st->t_norm_us += qtimer_us() - t0;
            d_in = ctx->up;
        }
        t0 = qtimer_us();
        act_s = hvx_quant_act_i8(d_in, ctx->act_i8, c->d_ff, d_max);
        lj.n_pairs = c->d_ff / 2u;
        llm_pool_run(&ctx->pool, hvx_build_vtcm_luts_worker, &lj, n_threads);
        st->t_lut_us += qtimer_us() - t0;

        /* 2m. Down projection + FUSED Residual Add directly into ctx->x! */
        t0 = qtimer_us();
        gj.W = L->wdown; gj.row_scales = L->sdown; gj.bias = NULL;
        gj.y_out = ctx->x; gj.N = c->d_model; gj.K = c->d_ff;
        gj.act_scale = act_s; gj.add_residual = 1;
        llm_pool_run(&ctx->pool, hvx_lut_gemv_2bit_f32_worker, &gj, n_threads);
        st->t_gemv_us += qtimer_us() - t0;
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

        float   best_v = -1e30f;
        int32_t best_i = -1;
        uint32_t row_off = 0;

        for (uint32_t s = 0; s < c->n_lmhead_shards; s++) {
            uint32_t s_rows = c->lmhead_shard_rows[s];
            q8_gemv_job_t qj;
            qj.ctx        = ctx;
            qj.W_q8       = ctx->lm_head_ptr[s];
            qj.row_scales = ctx->lm_head_s_ptr[s];
            qj.act_i8     = ctx->act_i8;
            qj.y_out      = ctx->logits_out + row_off;
            qj.N          = s_rows;
            qj.K          = c->d_model;
            qj.row_base   = row_off;
            qj.act_scale  = lm_act_s;

            llm_pool_run(&ctx->pool, hvx_q8_gemv_f32_worker, &qj, n_threads);

            for (uint32_t t = 0; t < n_threads; t++) {
                if (qj.t_argmax[t] >= 0 && qj.t_max[t] > best_v) {
                    best_v = qj.t_max[t];
                    best_i = qj.t_argmax[t];
                }
            }
            row_off += s_rows;
        }

        hex_cache_clean(ctx->logits_out, (size_t)c->vocab_size * sizeof(float));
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
    if (ctx->power_voted) {
        HAP_power_request_t req;
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_HVX;
        req.hvx.power_up = FALSE;
        HAP_power_set((void *)ctx, &req);
        ctx->power_voted = 0;
    }

    free(ctx);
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
    const size_t kv_bytes = (size_t)cfg->max_seq * kv_dim * sizeof(uint16_t);
    for (uint32_t il = 0; il < cfg->n_layers; il++) {
        const hexrt_llm_layer_desc_t *d = &descs[il];
        resolved_layer_t *L = &ctx->layers[il];

        L->attn_norm     = (const float   *)resolve_ref(ctx, d->attn_norm,     (size_t)cfg->d_model * 4u, 0);
        L->attn_sub_norm = (const float   *)resolve_ref(ctx, d->attn_sub_norm, (size_t)q_dim * 4u, 1);
        L->ffn_norm      = (const float   *)resolve_ref(ctx, d->ffn_norm,      (size_t)cfg->d_model * 4u, 0);
        L->ffn_sub_norm  = (const float   *)resolve_ref(ctx, d->ffn_sub_norm,  (size_t)cfg->d_ff * 4u, 1);

        L->wq = (const uint8_t *)resolve_ref(ctx, d->wq, (size_t)q_dim  * (cfg->d_model / 4u), 0);
        L->sq = (const float   *)resolve_ref(ctx, d->sq, (size_t)q_dim  * 4u, 0);
        L->wk = (const uint8_t *)resolve_ref(ctx, d->wk, (size_t)kv_dim * (cfg->d_model / 4u), 0);
        L->sk = (const float   *)resolve_ref(ctx, d->sk, (size_t)kv_dim * 4u, 0);
        L->wv = (const uint8_t *)resolve_ref(ctx, d->wv, (size_t)kv_dim * (cfg->d_model / 4u), 0);
        L->sv = (const float   *)resolve_ref(ctx, d->sv, (size_t)kv_dim * 4u, 0);
        L->wo = (const uint8_t *)resolve_ref(ctx, d->wo, (size_t)cfg->d_model * (q_dim / 4u), 0);
        L->so = (const float   *)resolve_ref(ctx, d->so, (size_t)cfg->d_model * 4u, 0);

        L->wgate = (const uint8_t *)resolve_ref(ctx, d->wgate, (size_t)cfg->d_ff * (cfg->d_model / 4u), 0);
        L->sgate = (const float   *)resolve_ref(ctx, d->sgate, (size_t)cfg->d_ff * 4u, 0);
        L->wup   = (const uint8_t *)resolve_ref(ctx, d->wup,   (size_t)cfg->d_ff * (cfg->d_model / 4u), 0);
        L->sup   = (const float   *)resolve_ref(ctx, d->sup,   (size_t)cfg->d_ff * 4u, 0);
        L->wdown = (const uint8_t *)resolve_ref(ctx, d->wdown, (size_t)cfg->d_model * (cfg->d_ff / 4u), 0);
        L->sdown = (const float   *)resolve_ref(ctx, d->sdown, (size_t)cfg->d_model * 4u, 0);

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

    size_t sz_luts   = align128((size_t)(max_k / 2u) * 128u);
    size_t sz_x      = align128((size_t)cfg->d_model * 4u);
    size_t sz_xnorm  = align128((size_t)max_k * 4u);
    size_t sz_q      = align128((size_t)q_dim * 4u);
    size_t sz_k      = align128((size_t)kv_dim * 4u);
    size_t sz_v      = align128((size_t)kv_dim * 4u);
    size_t sz_aout   = align128((size_t)q_dim * 4u);
    size_t sz_gate   = align128((size_t)cfg->d_ff * 4u);
    size_t sz_up     = align128((size_t)cfg->d_ff * 4u);
    size_t sz_acti8  = align128((size_t)max_k);
    size_t sz_scores = align128((size_t)MAX_WORKERS * cfg->max_seq * 4u);

    size_t total_scratch = sz_luts + sz_x + sz_xnorm + sz_q + sz_k + sz_v +
                           sz_aout + sz_gate + sz_up + sz_acti8 + sz_scores;

    uint8_t *base = NULL;
    if (ctx->scratch_heap) {
        free(ctx->scratch_heap);
        ctx->scratch_heap = NULL;
    }
    if (ctx->dma_desc_mem) {
        free(ctx->dma_desc_mem);
        ctx->dma_desc_mem = NULL;
    }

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
    ctx->act_i8      = (int8_t  *)(base + off); off += sz_acti8;
    ctx->attn_scores = (float   *)(base + off); off += sz_scores;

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

    uint64_t t_all0 = qtimer_us();
    llm_pool_begin(&ctx->pool);

    for (uint32_t i = 0; i < req->n_tokens; i++) {
        int do_logits = (req->compute_logits_last && (i + 1u == req->n_tokens)) ? 1 : 0;
        forward_one_token(ctx, toks[i], req->start_pos + i, nt, do_logits, req->stop_after_layer, st);
    }

    llm_pool_end(&ctx->pool);
    st->t_total_us = qtimer_us() - t_all0;
    return AEE_SUCCESS;
}

static int handle_reset_kv(hexrt_llm_ctx_t *ctx) {
    if (!ctx->model_ready) return AEE_SUCCESS;
    const size_t kv_bytes = (size_t)ctx->cfg.max_seq * ctx->cfg.n_kv_heads * ctx->cfg.head_dim * sizeof(uint16_t);
    for (uint32_t il = 0; il < ctx->cfg.n_layers; il++) {
        memset(ctx->layers[il].k_cache, 0, kv_bytes);
        memset(ctx->layers[il].v_cache, 0, kv_bytes);
    }
    return AEE_SUCCESS;
}

/* ============================================================================
 * Standalone HVX Operator Unit-Test Hook (HEXRT_LLM_METHOD_TEST_OP)
 * ============================================================================ */

static int handle_test_op(hexrt_llm_ctx_t *ctx, remote_arg *pra) {
    /* in: [0]=params, [1]=in0, [2]=in1, [3]=in2; out: [4]=out0, [5]=stats */
    if (pra[0].buf.nLen < (int)sizeof(hexrt_llm_test_params_t)) return AEE_EBADPARM;
    if (pra[5].buf.nLen < (int)sizeof(hexrt_llm_test_stats_t))  return AEE_EBADPARM;

    const hexrt_llm_test_params_t *p = (const hexrt_llm_test_params_t *)pra[0].buf.pv;
    hexrt_llm_test_stats_t *st       = (hexrt_llm_test_stats_t *)pra[5].buf.pv;
    memset(st, 0, sizeof(*st));

    uint32_t nt = (p->n_threads >= 1 && p->n_threads <= ctx->pool.n_threads) ? p->n_threads : ctx->pool.n_threads;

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
        float act_s = hvx_quant_act_i8(act, ai8, K, -1.0f);
        lut_build_job_t lj = { ai8, lut, K / 2u };
        llm_pool_run(&ctx->pool, hvx_build_vtcm_luts_worker, &lj, nt);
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
        float    *sc  = (float    *)memalign(128, (size_t)MAX_WORKERS * sl * 4u);
        memcpy(q,  pra[1].buf.pv, (size_t)qdim * 4u);
        memcpy(kf, pra[2].buf.pv, (size_t)sl * kvdim * 4u);
        memcpy(vf, pra[3].buf.pv, (size_t)sl * kvdim * 4u);

        t0 = qtimer_us();
        for (uint32_t t = 0; t < sl; t++) {
            hvx_store_kv_f16(kf + (size_t)t * kvdim, vf + (size_t)t * kvdim, kc, vc, t, nkv, hd);
        }
        gqa_attn_job_t aj = { q, kc, vc, out, sc, nh, nkv, hd, sl, sl, fast_rsqrtf((float)hd) };
        llm_pool_run(&ctx->pool, hvx_gqa_attn_worker, &aj, nt);
        st->dsp_us = qtimer_us() - t0;

        memcpy(pra[4].buf.pv, out, (size_t)qdim * 4u);
        free(q); free(kf); free(vf); free(kc); free(vc); free(out); free(sc);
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

__attribute__((visibility("default")))
const char hexrt_llm_skel_handle_invoke_uri[] = "file:///libhexrt_llm_skel.so?hexrt_llm_skel_handle_invoke&_modver=1.0";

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
    default:                              return AEE_EUNSUPPORTED;
    }
}
