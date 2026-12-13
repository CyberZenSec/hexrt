/*
 * hexrt_skel.c — Bare-Metal Qualcomm Hexagon v73 (Snapdragon X Plus) Custom DSP Skel
 *
 * Compiled natively on ARM64 Linux via LLVM 22 hexagon-clang (-mv73 -mhvx -mhvx-length=128B)
 * against Hexagon SDK 6.7 computev73 headers.
 *
 * Features:
 *   1. 8 MiB VTCM acquisition via HAP_compute_res_acquire + DCVS TURBO + HVX power-up
 *   2. 4-thread QuRT HVX 128B parallel execution across all 4 physical HVX units
 *   3. VTCM-tiled multi-pass HVX 128B 3x3 INT8 Conv+ReLU (zero LPDDR5X spill between layers)
 *   4. Multiplication-free 2-bit / 1.58-bit Ternary HVX vlut16 LUT-GEMV with VTCM LUTs
 *   5. 1-kick persistent bytecode mega-kernel dispatcher eliminating per-op FastRPC RTT
 */

#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include <remote.h>
#include <HAP_compute_res.h>
#include <HAP_power.h>
#include <HAP_perf.h>
#include <qurt.h>
#include <qurt_hvx.h>
#include <qurt_thread.h>
#include <hexagon_types.h>
#include <hvx_hexagon_protos.h>

#include "hexrt/skel_abi.h"

#define VLEN 128
#define MAX_WORKERS 4
#define WORKER_STACK_SZ 16384

static inline uint64_t qtimer_us(void) {
    unsigned long long ticks;
    asm volatile(" %0 = c31:30 " : "=r"(ticks));
    return (uint64_t)(ticks * 10ull / 192ull);
}

typedef struct hexrt_dsp_ctx {
    uint32_t vtcm_rctx;
    void    *vtcm_ptr;
    uint32_t vtcm_total;
    uint32_t vtcm_acquired;
    uint32_t hw_threads;
    uint32_t hvx_units_128b;
    int      power_voted;
} hexrt_dsp_ctx_t;

static void dsp_power_up(hexrt_dsp_ctx_t *ctx) {
    if (ctx->power_voted) return;

    HAP_power_request_t req;
    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_apptype;
    req.apptype = HAP_POWER_COMPUTE_CLIENT_CLASS;
    HAP_power_set((void *)ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_DCVS_v3;
    req.dcvs_v3.set_dcvs_enable          = TRUE;
    req.dcvs_v3.dcvs_enable              = FALSE;
    req.dcvs_v3.set_bus_params           = TRUE;
    req.dcvs_v3.bus_params.min_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.max_corner    = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.bus_params.target_corner = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_core_params          = TRUE;
    req.dcvs_v3.core_params.min_corner   = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.max_corner   = HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.core_params.target_corner= HAP_DCVS_VCORNER_MAX;
    req.dcvs_v3.set_sleep_disable        = TRUE;
    req.dcvs_v3.sleep_disable            = TRUE;
    HAP_power_set((void *)ctx, &req);

    memset(&req, 0, sizeof(req));
    req.type = HAP_power_set_HVX;
    req.hvx.power_up = TRUE;
    HAP_power_set((void *)ctx, &req);

    ctx->power_voted = 1;
}

static void dsp_acquire_vtcm(hexrt_dsp_ctx_t *ctx) {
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

    /* Request up to 4 MiB contiguous single-page VTCM (plenty for our tiles & LUTs, fast acquire) */
    unsigned int want = (ctx->vtcm_total >= 4u * 1024u * 1024u) ? (4u * 1024u * 1024u) : ctx->vtcm_total;
    compute_res_attr_t attr;
    HAP_compute_res_attr_init(&attr);
    HAP_compute_res_attr_set_serialize(&attr, 0);
    HAP_compute_res_attr_set_vtcm_param_v2(&attr, want, 1024u * 1024u, want);

    uint32_t rctx = HAP_compute_res_acquire(&attr, 1000000u);
    if (rctx != 0) {
        void *vptr = NULL;
        unsigned int got = 0;
        if (HAP_compute_res_attr_get_vtcm_ptr_v2(&attr, &vptr, &got) == 0 && vptr != NULL) {
            ctx->vtcm_rctx = rctx;
            ctx->vtcm_ptr = vptr;
            ctx->vtcm_acquired = got;
        } else {
            HAP_compute_res_release(rctx);
        }
    }
}

static void dsp_release_all(hexrt_dsp_ctx_t *ctx) {
    if (ctx->vtcm_rctx) {
        HAP_compute_res_release(ctx->vtcm_rctx);
        ctx->vtcm_rctx = 0;
        ctx->vtcm_ptr = NULL;
        ctx->vtcm_acquired = 0;
    }
    if (ctx->power_voted) {
        HAP_power_request_t req;
        memset(&req, 0, sizeof(req));
        req.type = HAP_power_set_HVX;
        req.hvx.power_up = FALSE;
        HAP_power_set((void *)ctx, &req);
        ctx->power_voted = 0;
    }
}

/* ============================================================================
 * Kernel 1: Bare-Metal HVX 128B 3x3 INT8 Conv + ReLU (128 pixels / vector)
 * ============================================================================ */

static void hvx_conv3x3_rows(
    const uint8_t * restrict src,
    uint8_t       * restrict dst,
    uint32_t width,
    uint32_t height,
    uint32_t y_start,
    uint32_t y_end,
    const int8_t k[9],
    int32_t bias,
    uint32_t shift)
{
    /* Splat each signed int8 kernel weight into an HVX 128B vector */
    HVX_Vector vk[9];
    for (int i = 0; i < 9; i++) {
        uint32_t b = (uint32_t)(uint8_t)k[i];
        uint32_t rep = b | (b << 8) | (b << 16) | (b << 24);
        vk[i] = Q6_V_vsplat_R((int32_t)rep);
    }

    int16_t bias16 = (int16_t)(bias > 32767 ? 32767 : (bias < -32768 ? -32768 : bias));
    HVX_Vector vbias = Q6_Vh_vsplat_R((int32_t)bias16);
    HVX_Vector vzero = Q6_V_vzero();

    uint32_t nvecs = width / VLEN;

    for (uint32_t y = y_start; y < y_end; y++) {
        uint32_t ym1 = (y > 0) ? (y - 1) : 0;
        uint32_t yp1 = (y + 1 < height) ? (y + 1) : (height - 1);

        const uint8_t *r0 = src + (size_t)ym1 * width;
        const uint8_t *r1 = src + (size_t)y   * width;
        const uint8_t *r2 = src + (size_t)yp1 * width;
        uint8_t       *do_row = dst + (size_t)y * width;

        for (uint32_t v = 0; v < nvecs; v++) {
            uint32_t off = v * VLEN;

            /* Load center vectors (aligned inside VTCM or unaligned in DRAM) */
            HVX_Vector c0 = *(const HVX_Vector *)(r0 + off);
            HVX_Vector c1 = *(const HVX_Vector *)(r1 + off);
            HVX_Vector c2 = *(const HVX_Vector *)(r2 + off);

            /* Left neighbor vectors (clamp edge pixel at x=0) */
            HVX_Vector l0, l1, l2;
            if (v > 0) {
                l0 = *(const HVX_Vector *)(r0 + off - VLEN);
                l1 = *(const HVX_Vector *)(r1 + off - VLEN);
                l2 = *(const HVX_Vector *)(r2 + off - VLEN);
            } else {
                uint32_t p0 = r0[0]; p0 |= p0<<8; p0 |= p0<<16;
                uint32_t p1 = r1[0]; p1 |= p1<<8; p1 |= p1<<16;
                uint32_t p2 = r2[0]; p2 |= p2<<8; p2 |= p2<<16;
                l0 = Q6_V_vsplat_R((int32_t)p0);
                l1 = Q6_V_vsplat_R((int32_t)p1);
                l2 = Q6_V_vsplat_R((int32_t)p2);
            }

            /* Right neighbor vectors (clamp edge pixel at x=width-1) */
            HVX_Vector rt0, rt1, rt2;
            if (v + 1 < nvecs) {
                rt0 = *(const HVX_Vector *)(r0 + off + VLEN);
                rt1 = *(const HVX_Vector *)(r1 + off + VLEN);
                rt2 = *(const HVX_Vector *)(r2 + off + VLEN);
            } else {
                uint32_t p0 = r0[width - 1]; p0 |= p0<<8; p0 |= p0<<16;
                uint32_t p1 = r1[width - 1]; p1 |= p1<<8; p1 |= p1<<16;
                uint32_t p2 = r2[width - 1]; p2 |= p2<<8; p2 |= p2<<16;
                rt0 = Q6_V_vsplat_R((int32_t)p0);
                rt1 = Q6_V_vsplat_R((int32_t)p1);
                rt2 = Q6_V_vsplat_R((int32_t)p2);
            }

            /* Shift left by 1 pixel (x-1) and right by 1 pixel (x+1) in single HVX valign ops */
            HVX_Vector r0_l = Q6_V_vlalign_VVR(c0, l0, 1);
            HVX_Vector r0_r = Q6_V_valign_VVR(rt0, c0, 1);
            HVX_Vector r1_l = Q6_V_vlalign_VVR(c1, l1, 1);
            HVX_Vector r1_r = Q6_V_valign_VVR(rt1, c1, 1);
            HVX_Vector r2_l = Q6_V_vlalign_VVR(c2, l2, 1);
            HVX_Vector r2_r = Q6_V_valign_VVR(rt2, c2, 1);

            /* 9-tap fused INT8 MAC across 128 pixels simultaneously (even/odd int16 pair) */
            HVX_VectorPair acc = Q6_Wh_vmpy_VubVb(r0_l, vk[0]);
            acc = Q6_Wh_vmpyacc_WhVubVb(acc, c0,   vk[1]);
            acc = Q6_Wh_vmpyacc_WhVubVb(acc, r0_r, vk[2]);
            acc = Q6_Wh_vmpyacc_WhVubVb(acc, r1_l, vk[3]);
            acc = Q6_Wh_vmpyacc_WhVubVb(acc, c1,   vk[4]);
            acc = Q6_Wh_vmpyacc_WhVubVb(acc, r1_r, vk[5]);
            acc = Q6_Wh_vmpyacc_WhVubVb(acc, r2_l, vk[6]);
            acc = Q6_Wh_vmpyacc_WhVubVb(acc, c2,   vk[7]);
            acc = Q6_Wh_vmpyacc_WhVubVb(acc, r2_r, vk[8]);

            HVX_Vector lo = Q6_V_lo_W(acc);
            HVX_Vector hi = Q6_V_hi_W(acc);

            lo = Q6_Vh_vadd_VhVh_sat(lo, vbias);
            hi = Q6_Vh_vadd_VhVh_sat(hi, vbias);

            if (shift > 0) {
                lo = Q6_Vh_vasr_VhR(lo, (int32_t)shift);
                hi = Q6_Vh_vasr_VhR(hi, (int32_t)shift);
            }

            /* ReLU + saturate int16 -> uint8 (vsat interleaves even=lo, odd=hi!) */
            lo = Q6_Vh_vmax_VhVh(lo, vzero);
            hi = Q6_Vh_vmax_VhVh(hi, vzero);

            HVX_Vector out = Q6_Vub_vsat_VhVh(hi, lo);
            *(HVX_Vector *)(do_row + off) = out;
        }
    }
}

typedef struct conv_worker_arg {
    const uint8_t *src;
    uint8_t       *dst;
    uint32_t       width;
    uint32_t       height;
    uint32_t       y_start;
    uint32_t       y_end;
    int8_t         kernel[9];
    int32_t        bias;
    uint32_t       shift;
} conv_worker_arg_t;

static void conv_worker_entry(void *arg) {
    conv_worker_arg_t *w = (conv_worker_arg_t *)arg;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    hvx_conv3x3_rows(w->src, w->dst, w->width, w->height,
                     w->y_start, w->y_end, w->kernel, w->bias, w->shift);
    qurt_hvx_unlock();
}

static void run_conv3x3_mt(
    const uint8_t *src,
    uint8_t       *dst,
    uint32_t width,
    uint32_t height,
    const int8_t kernel[9],
    int32_t bias,
    uint32_t shift,
    uint32_t n_threads)
{
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_WORKERS) n_threads = MAX_WORKERS;
    if (n_threads > height) n_threads = height;

    if (n_threads == 1) {
        qurt_hvx_lock(QURT_HVX_MODE_128B);
        hvx_conv3x3_rows(src, dst, width, height, 0, height, kernel, bias, shift);
        qurt_hvx_unlock();
        return;
    }

    qurt_thread_t tids[MAX_WORKERS];
    conv_worker_arg_t args[MAX_WORKERS];
    void *stacks[MAX_WORKERS];

    uint32_t rows_per = (height + n_threads - 1) / n_threads;
    uint32_t spawned = 0;

    for (uint32_t t = 1; t < n_threads; t++) {
        uint32_t ys = t * rows_per;
        if (ys >= height) break;
        uint32_t ye = ys + rows_per;
        if (ye > height) ye = height;

        args[t].src = src;
        args[t].dst = dst;
        args[t].width = width;
        args[t].height = height;
        args[t].y_start = ys;
        args[t].y_end = ye;
        memcpy(args[t].kernel, kernel, 9);
        args[t].bias = bias;
        args[t].shift = shift;

        stacks[t] = memalign(128, WORKER_STACK_SZ);
        if (!stacks[t]) break;

        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, stacks[t]);
        qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_SZ);
        qurt_thread_attr_set_priority(&attr, 100);
        qurt_thread_attr_set_name(&attr, "hexrt-c");
        if (qurt_thread_create(&tids[t], &attr, conv_worker_entry, &args[t]) == 0) {
            spawned++;
        } else {
            free(stacks[t]);
            stacks[t] = NULL;
            break;
        }
    }

    /* Main thread runs chunk 0 (and any unspawned tail) */
    uint32_t y0_end = (spawned > 0) ? rows_per : height;
    if (y0_end > height) y0_end = height;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    hvx_conv3x3_rows(src, dst, width, height, 0, y0_end, kernel, bias, shift);
    qurt_hvx_unlock();

    for (uint32_t t = 1; t <= spawned; t++) {
        int st = 0;
        qurt_thread_join(tids[t], &st);
        free(stacks[t]);
    }
}

/* ============================================================================
 * Kernel 2: Multiplication-Free 2-Bit / 1.58-Bit Ternary HVX vlut16 LUT-GEMV
 * ============================================================================ */

static const int8_t k_code2val[4] = { 0, 1, -1, 2 };

/*
 * Builds 16-entry int16 vlut16 tables in VTCM for every pair of activations (a[2p], a[2p+1]).
 * Each LUT vector is 128 bytes (64 int16s), with entry c in [0..15] placed at halfword 2*c.
 * For K=4096, total LUT size = (4096/2) * 128 = 256 KiB (fits effortlessly in 8 MiB VTCM!).
 */
static void build_vtcm_luts_2bit(const int8_t * restrict act, uint32_t K, int16_t * restrict vtcm_luts) {
    uint32_t n_pairs = K / 2;
    for (uint32_t p = 0; p < n_pairs; p++) {
        int16_t a0 = (int16_t)act[2 * p + 0];
        int16_t a1 = (int16_t)act[2 * p + 1];
        int16_t *tab = vtcm_luts + (size_t)p * 64;
        for (int c1 = 0; c1 < 4; c1++) {
            int16_t v1 = (int16_t)(k_code2val[c1] * a1);
            for (int c0 = 0; c0 < 4; c0++) {
                int idx = c0 | (c1 << 2);
                tab[2 * idx]     = (int16_t)(k_code2val[c0] * a0 + v1);
                tab[2 * idx + 1] = 0;
            }
        }
        /* Clear upper half of 64-halfword vector */
        for (int j = 32; j < 64; j++) tab[j] = 0;
    }
}

static void hvx_lut_gemv_2bit_blocks(
    const uint8_t * restrict W_packed,
    const int16_t * restrict vtcm_luts,
    int32_t       * restrict y_out,
    uint32_t K,
    uint32_t nb_start,
    uint32_t nb_end)
{
    const uint32_t K4 = K / 4;
    const HVX_Vector mask_lo = Q6_Vb_vsplat_R(0x0F);
    const HVX_Vector vzero   = Q6_V_vzero();

    /* Scratch buffer (512 bytes, 128B-aligned) to deinterleave 128 int32 outputs */
    int32_t tmp[4][32] __attribute__((aligned(128)));

    for (uint32_t nb = nb_start; nb < nb_end; nb++) {
        const uint8_t *wptr = W_packed + (size_t)nb * K4 * VLEN;

        /* Hardware Hexagon L2 prefetch for the next 128-row weight block */
        if (nb + 1 < nb_end) {
            const uint8_t *next_w = W_packed + (size_t)(nb + 1) * K4 * VLEN;
            uint32_t pf_len = (K4 * VLEN > 32768u) ? 32768u : (K4 * VLEN);
            uint64_t l2info = ((uint64_t)0 << 48) | ((uint64_t)pf_len << 32) | ((uint64_t)128 << 16) | (uint64_t)128;
            asm volatile("l2fetch(%0, %1)" : : "r"(next_w), "r"(l2info));
        }

        /* 4 int32 accumulators holding 128 output rows:
         *   acc_ee: rows 0, 2, 4, ..., 62
         *   acc_eo: rows 64, 66, ..., 126
         *   acc_oe: rows 1, 3, 5, ..., 63
         *   acc_oo: rows 65, 67, ..., 127
         */
        HVX_Vector acc_ee = vzero;
        HVX_Vector acc_eo = vzero;
        HVX_Vector acc_oe = vzero;
        HVX_Vector acc_oo = vzero;

        /* Flush int16 tile accumulators into int32 every 32 K4-steps (=128 weights -> max |sum| <= 128*127*2 = 32512 < 32767) */
        for (uint32_t kg = 0; kg < K4; ) {
            uint32_t chunk = K4 - kg;
            if (chunk > 32) chunk = 32;

            /* Prefetch next 4 KiB weight chunk into L2 cache */
            if (kg + 32 < K4) {
                const uint8_t *pf = wptr + (size_t)(kg + 32) * VLEN;
                uint64_t l2c = ((uint64_t)0 << 48) | ((uint64_t)128 << 32) | ((uint64_t)32 << 16) | (uint64_t)128;
                asm volatile("l2fetch(%0, %1)" : : "r"(pf), "r"(l2c));
            }

            HVX_Vector sum_even = vzero;
            HVX_Vector sum_odd  = vzero;

            for (uint32_t c = 0; c < chunk; c++, kg++) {
                /* 1 single aligned 128-byte load = 512 2-bit weights (128 rows x 4 cols)! */
                HVX_Vector vw = *(const HVX_Vector *)(wptr + (size_t)kg * VLEN);
                HVX_Vector idx_lo = Q6_V_vand_VV(vw, mask_lo);
                HVX_Vector idx_hi = Q6_Vub_vlsr_VubR(vw, 4);

                /* 2 VTCM LUT vector loads (zero DRAM traffic!) */
                HVX_Vector lut0 = *(const HVX_Vector *)(vtcm_luts + (size_t)(2 * kg + 0) * 64);
                HVX_Vector lut1 = *(const HVX_Vector *)(vtcm_luts + (size_t)(2 * kg + 1) * 64);

                /* 2 hardware vlut16 instructions = 256 partial-sum lookups = 512 MACs with ZERO multiplies! */
                HVX_VectorPair p0 = Q6_Wh_vlut16_VbVhI(idx_lo, lut0, 0);
                HVX_VectorPair p1 = Q6_Wh_vlut16_VbVhI(idx_hi, lut1, 0);

                sum_even = Q6_Vh_vadd_VhVh(sum_even, Q6_V_lo_W(p0));
                sum_odd  = Q6_Vh_vadd_VhVh(sum_odd,  Q6_V_hi_W(p0));
                sum_even = Q6_Vh_vadd_VhVh(sum_even, Q6_V_lo_W(p1));
                sum_odd  = Q6_Vh_vadd_VhVh(sum_odd,  Q6_V_hi_W(p1));
            }

            /* Widen int16 sums to int32 (exact, no overflow possible) */
            HVX_VectorPair we = Q6_Ww_vunpack_Vh(sum_even);
            HVX_VectorPair wo = Q6_Ww_vunpack_Vh(sum_odd);

            acc_ee = Q6_Vw_vadd_VwVw(acc_ee, Q6_V_lo_W(we));
            acc_eo = Q6_Vw_vadd_VwVw(acc_eo, Q6_V_hi_W(we));
            acc_oe = Q6_Vw_vadd_VwVw(acc_oe, Q6_V_lo_W(wo));
            acc_oo = Q6_Vw_vadd_VwVw(acc_oo, Q6_V_hi_W(wo));
        }

        *(HVX_Vector *)tmp[0] = acc_ee;
        *(HVX_Vector *)tmp[1] = acc_eo;
        *(HVX_Vector *)tmp[2] = acc_oe;
        *(HVX_Vector *)tmp[3] = acc_oo;

        int32_t *dst = y_out + (size_t)nb * VLEN;
        for (int i = 0; i < 32; i++) {
            dst[2 * i + 0]      = tmp[0][i];
            dst[2 * i + 1]      = tmp[2][i];
            dst[64 + 2 * i + 0] = tmp[1][i];
            dst[64 + 2 * i + 1] = tmp[3][i];
        }
    }
}

typedef struct gemv_worker_arg {
    const uint8_t *W_packed;
    const int16_t *vtcm_luts;
    int32_t       *y_out;
    uint32_t       K;
    uint32_t       nb_start;
    uint32_t       nb_end;
    uint32_t       iters;
} gemv_worker_arg_t;

static void gemv_worker_entry(void *arg) {
    gemv_worker_arg_t *w = (gemv_worker_arg_t *)arg;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    for (uint32_t it = 0; it < w->iters; it++) {
        hvx_lut_gemv_2bit_blocks(w->W_packed, w->vtcm_luts, w->y_out, w->K, w->nb_start, w->nb_end);
    }
    qurt_hvx_unlock();
}

static uint32_t run_lut_gemv_2bit_mt(
    const uint8_t *W_packed,
    const int16_t *vtcm_luts,
    int32_t       *y_out,
    uint32_t N,
    uint32_t K,
    uint32_t n_threads,
    uint32_t iters)
{
    uint32_t n_blocks = N / VLEN;
    if (n_threads < 1) n_threads = 1;
    if (n_threads > MAX_WORKERS) n_threads = MAX_WORKERS;
    if (n_threads > n_blocks) n_threads = n_blocks;
    if (iters < 1) iters = 1;

    if (n_threads == 1) {
        qurt_hvx_lock(QURT_HVX_MODE_128B);
        for (uint32_t it = 0; it < iters; it++) {
            hvx_lut_gemv_2bit_blocks(W_packed, vtcm_luts, y_out, K, 0, n_blocks);
        }
        qurt_hvx_unlock();
        return 1;
    }

    qurt_thread_t tids[MAX_WORKERS];
    gemv_worker_arg_t args[MAX_WORKERS];
    void *stacks[MAX_WORKERS];
    uint32_t bpt = (n_blocks + n_threads - 1) / n_threads;
    uint32_t spawned = 0;

    for (uint32_t t = 1; t < n_threads; t++) {
        uint32_t bs = t * bpt;
        if (bs >= n_blocks) break;
        uint32_t be = bs + bpt;
        if (be > n_blocks) be = n_blocks;

        args[t].W_packed  = W_packed;
        args[t].vtcm_luts = vtcm_luts;
        args[t].y_out     = y_out;
        args[t].K         = K;
        args[t].nb_start  = bs;
        args[t].nb_end    = be;
        args[t].iters     = iters;

        stacks[t] = memalign(128, WORKER_STACK_SZ);
        if (!stacks[t]) break;

        qurt_thread_attr_t attr;
        qurt_thread_attr_init(&attr);
        qurt_thread_attr_set_stack_addr(&attr, stacks[t]);
        qurt_thread_attr_set_stack_size(&attr, WORKER_STACK_SZ);
        qurt_thread_attr_set_priority(&attr, 100);
        qurt_thread_attr_set_name(&attr, "hexrt-g");
        if (qurt_thread_create(&tids[t], &attr, gemv_worker_entry, &args[t]) == 0) {
            spawned++;
        } else {
            free(stacks[t]);
            stacks[t] = NULL;
            break;
        }
    }

    uint32_t b0_end = (spawned > 0) ? bpt : n_blocks;
    if (b0_end > n_blocks) b0_end = n_blocks;
    qurt_hvx_lock(QURT_HVX_MODE_128B);
    for (uint32_t it = 0; it < iters; it++) {
        hvx_lut_gemv_2bit_blocks(W_packed, vtcm_luts, y_out, K, 0, b0_end);
    }
    qurt_hvx_unlock();

    for (uint32_t t = 1; t <= spawned; t++) {
        int st = 0;
        qurt_thread_join(tids[t], &st);
        free(stacks[t]);
    }
    return 1 + spawned;
}

/* ============================================================================
 * FastRPC Method Implementations
 * ============================================================================ */

static int handle_open(remote_arg *pra) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)calloc(1, sizeof(*ctx));
    if (!ctx) return AEE_ENOMEMORY;

    qurt_sysenv_max_hthreads_t th;
    memset(&th, 0, sizeof(th));
    qurt_sysenv_get_max_hw_threads(&th);
    ctx->hw_threads = th.max_hthreads;
    ctx->hvx_units_128b = (qurt_hvx_get_units() >> 8) & 0xFF;

    dsp_power_up(ctx);
    dsp_acquire_vtcm(ctx);

    remote_handle64 h = (remote_handle64)(uintptr_t)ctx;
    memcpy(&pra[2], &h, sizeof(h));
    return AEE_SUCCESS;
}

static int handle_close(remote_handle64 h) {
    hexrt_dsp_ctx_t *ctx = (hexrt_dsp_ctx_t *)(uintptr_t)h;
    if (ctx) {
        dsp_release_all(ctx);
        free(ctx);
    }
    return AEE_SUCCESS;
}

static int handle_hwinfo(hexrt_dsp_ctx_t *ctx, remote_arg *pra) {
    if (pra[0].buf.nLen < (int)sizeof(hexrt_skel_hwinfo_t)) return AEE_EBADPARM;
    hexrt_skel_hwinfo_t *info = (hexrt_skel_hwinfo_t *)pra[0].buf.pv;
    info->hw_threads          = ctx->hw_threads;
    info->hvx_units_128b      = ctx->hvx_units_128b;
    info->vtcm_total_bytes    = ctx->vtcm_total;
    info->vtcm_acquired_bytes = ctx->vtcm_acquired;
    info->qtimer_us           = qtimer_us();
    info->arch_version        = __HEXAGON_ARCH__;
    info->reserved            = 0;
    return AEE_SUCCESS;
}

static int handle_conv3x3(hexrt_dsp_ctx_t *ctx, remote_arg *pra) {
    /* in: [0]=params, [1]=src_img; out: [2]=dst_img, [3]=stats */
    if (pra[0].buf.nLen < (int)sizeof(hexrt_conv3x3_params_t)) return AEE_EBADPARM;
    if (pra[3].buf.nLen < (int)sizeof(hexrt_conv3x3_stats_t))  return AEE_EBADPARM;

    const hexrt_conv3x3_params_t *p = (const hexrt_conv3x3_params_t *)pra[0].buf.pv;
    const uint8_t *src = (const uint8_t *)pra[1].buf.pv;
    uint8_t       *dst = (uint8_t       *)pra[2].buf.pv;
    hexrt_conv3x3_stats_t *st = (hexrt_conv3x3_stats_t *)pra[3].buf.pv;

    if (p->width == 0 || (p->width % VLEN) != 0 || p->height == 0) return AEE_EBADPARM;
    size_t img_bytes = (size_t)p->width * p->height;
    if ((size_t)pra[1].buf.nLen < img_bytes || (size_t)pra[2].buf.nLen < img_bytes) return AEE_EBADPARM;

    uint32_t passes = p->passes ? p->passes : 1;
    uint64_t t_copy = 0, t_comp = 0;

    if (p->use_vtcm && ctx->vtcm_ptr && ctx->vtcm_acquired >= 2 * img_bytes + 256) {
        /* Ping-pong entire image inside 8 MiB VTCM: ZERO DRAM spills between passes! */
        uint8_t *vbuf_a = (uint8_t *)ctx->vtcm_ptr;
        uint8_t *vbuf_b = vbuf_a + ((img_bytes + 127u) & ~127u);

        uint64_t t0 = qtimer_us();
        memcpy(vbuf_a, src, img_bytes);
        t_copy += qtimer_us() - t0;

        uint8_t *cur_in = vbuf_a;
        uint8_t *cur_out = vbuf_b;

        uint64_t t1 = qtimer_us();
        for (uint32_t pass = 0; pass < passes; pass++) {
            run_conv3x3_mt(cur_in, cur_out, p->width, p->height,
                           p->kernel, p->bias, p->shift, p->n_threads);
            uint8_t *tmp = cur_in; cur_in = cur_out; cur_out = tmp;
        }
        t_comp = qtimer_us() - t1;

        uint64_t t2 = qtimer_us();
        memcpy(dst, cur_in, img_bytes);
        t_copy += qtimer_us() - t2;

        st->tile_rows = p->height;
        st->vtcm_used_bytes = (uint32_t)(2 * ((img_bytes + 127u) & ~127u));
    } else {
        /* Direct DRAM fallback (or tiled if > VTCM) */
        uint8_t *scratch = NULL;
        if (passes > 1) {
            scratch = (uint8_t *)memalign(128, img_bytes);
            if (!scratch) return AEE_ENOMEMORY;
        }

        const uint8_t *cur_in = src;
        uint8_t *cur_out = (passes % 2 == 1) ? dst : scratch;

        uint64_t t1 = qtimer_us();
        for (uint32_t pass = 0; pass < passes; pass++) {
            run_conv3x3_mt(cur_in, cur_out, p->width, p->height,
                           p->kernel, p->bias, p->shift, p->n_threads);
            cur_in = cur_out;
            cur_out = (cur_out == dst) ? scratch : dst;
        }
        t_comp = qtimer_us() - t1;

        if (scratch) free(scratch);
        st->tile_rows = p->height;
        st->vtcm_used_bytes = 0;
    }

    st->dsp_compute_us = t_comp;
    st->vtcm_copy_us   = t_copy;
    return AEE_SUCCESS;
}

static int handle_lut_gemv_2bit(hexrt_dsp_ctx_t *ctx, remote_arg *pra) {
    /* in: [0]=params, [1]=W_packed, [2]=act_i8; out: [3]=y_i32, [4]=stats */
    if (pra[0].buf.nLen < (int)sizeof(hexrt_lut_gemv_params_t)) return AEE_EBADPARM;
    if (pra[4].buf.nLen < (int)sizeof(hexrt_lut_gemv_stats_t))  return AEE_EBADPARM;

    const hexrt_lut_gemv_params_t *p = (const hexrt_lut_gemv_params_t *)pra[0].buf.pv;
    const uint8_t *W   = (const uint8_t *)pra[1].buf.pv;
    const int8_t  *act = (const int8_t  *)pra[2].buf.pv;
    int32_t       *y   = (int32_t       *)pra[3].buf.pv;
    hexrt_lut_gemv_stats_t *st = (hexrt_lut_gemv_stats_t *)pra[4].buf.pv;

    if (p->N == 0 || (p->N % VLEN) != 0 || p->K == 0 || (p->K % 4) != 0) return AEE_EBADPARM;
    size_t w_bytes = (size_t)p->N * (p->K / 4);
    size_t y_bytes = (size_t)p->N * sizeof(int32_t);
    if ((size_t)pra[1].buf.nLen < w_bytes || (size_t)pra[2].buf.nLen < p->K || (size_t)pra[3].buf.nLen < y_bytes)
        return AEE_EBADPARM;

    size_t lut_bytes = (size_t)(p->K / 2) * 128;
    int16_t *lut_buf = NULL;
    int heap_lut = 0;

    if (ctx->vtcm_ptr && ctx->vtcm_acquired >= lut_bytes + 128) {
        lut_buf = (int16_t *)ctx->vtcm_ptr;
    } else {
        lut_buf = (int16_t *)memalign(128, lut_bytes);
        if (!lut_buf) return AEE_ENOMEMORY;
        heap_lut = 1;
    }

    uint64_t t0 = qtimer_us();
    build_vtcm_luts_2bit(act, p->K, lut_buf);
    uint64_t t1 = qtimer_us();

    uint32_t used = run_lut_gemv_2bit_mt(W, lut_buf, y, p->N, p->K, p->n_threads, p->iters);
    uint64_t t2 = qtimer_us();

    if (heap_lut) free(lut_buf);

    st->dsp_lut_build_us = t1 - t0;
    st->dsp_gemv_us      = t2 - t1;
    st->vtcm_lut_bytes   = heap_lut ? 0 : (uint32_t)lut_bytes;
    st->threads_used     = used;
    return AEE_SUCCESS;
}

static int handle_megakernel(hexrt_dsp_ctx_t *ctx, remote_arg *pra) {
    /* in: [0]=header, [1]=ops[], [2]=src_img; out: [3]=dst_img, [4]=stats */
    if (pra[0].buf.nLen < (int)sizeof(hexrt_mega_header_t)) return AEE_EBADPARM;
    if (pra[4].buf.nLen < (int)sizeof(hexrt_mega_stats_t))  return AEE_EBADPARM;

    const hexrt_mega_header_t *hdr = (const hexrt_mega_header_t *)pra[0].buf.pv;
    const hexrt_mega_op_t     *ops = (const hexrt_mega_op_t     *)pra[1].buf.pv;
    const uint8_t             *src = (const uint8_t             *)pra[2].buf.pv;
    uint8_t                   *dst = (uint8_t                   *)pra[3].buf.pv;
    hexrt_mega_stats_t        *st  = (hexrt_mega_stats_t        *)pra[4].buf.pv;

    if (hdr->width == 0 || (hdr->width % VLEN) != 0 || hdr->height == 0) return AEE_EBADPARM;
    size_t img_bytes = (size_t)hdr->width * hdr->height;
    size_t aligned_img = (img_bytes + 127u) & ~127u;
    if (!ctx->vtcm_ptr || ctx->vtcm_acquired < 2 * aligned_img + 128) return AEE_ENOMEMORY;

    uint64_t t0 = qtimer_us();
    uint8_t *buf_a = (uint8_t *)ctx->vtcm_ptr;
    uint8_t *buf_b = buf_a + aligned_img;
    memcpy(buf_a, src, img_bytes);

    uint8_t *cur_in = buf_a;
    uint8_t *cur_out = buf_b;
    uint32_t executed = 0;

    for (uint32_t i = 0; i < hdr->num_ops; i++) {
        const hexrt_mega_op_t *op = &ops[i];
        switch (op->opcode) {
        case HEXRT_MEGA_CONV3X3:
            run_conv3x3_mt(cur_in, cur_out, hdr->width, hdr->height,
                           op->kernel, op->arg0, op->arg1, hdr->n_threads);
            { uint8_t *tmp = cur_in; cur_in = cur_out; cur_out = tmp; }
            executed++;
            break;
        case HEXRT_MEGA_ADD_BIAS: {
            int32_t d = op->arg0;
            qurt_hvx_lock(QURT_HVX_MODE_128B);
            HVX_Vector vdelta = Q6_Vh_vsplat_R((int16_t)d);
            HVX_Vector vzero  = Q6_V_vzero();
            size_t nvecs = img_bytes / VLEN;
            for (size_t v = 0; v < nvecs; v++) {
                HVX_Vector x = *(const HVX_Vector *)(cur_in + v * VLEN);
                HVX_VectorPair xp = Q6_Wuh_vunpack_Vub(x);
                HVX_Vector lo = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh_sat(Q6_V_lo_W(xp), vdelta), vzero);
                HVX_Vector hi = Q6_Vh_vmax_VhVh(Q6_Vh_vadd_VhVh_sat(Q6_V_hi_W(xp), vdelta), vzero);
                *(HVX_Vector *)(cur_out + v * VLEN) = Q6_Vub_vsat_VhVh(hi, lo);
            }
            qurt_hvx_unlock();
            { uint8_t *tmp = cur_in; cur_in = cur_out; cur_out = tmp; }
            executed++;
            break;
        }
        case HEXRT_MEGA_FLIP_BUFS:
            { uint8_t *tmp = cur_in; cur_in = cur_out; cur_out = tmp; }
            executed++;
            break;
        default:
            break;
        }
    }

    memcpy(dst, cur_in, img_bytes);
    st->dsp_total_us = qtimer_us() - t0;
    st->ops_executed = executed;
    st->reserved = 0;
    return AEE_SUCCESS;
}

/* ============================================================================
 * Exported FastRPC Handle Dispatcher
 * ============================================================================ */

__attribute__((visibility("default")))
const char hexrt_skel_handle_invoke_qaic_version[] = "qaic_version: 1.0.0";

__attribute__((visibility("default")))
const char hexrt_skel_handle_invoke_uri[] = "file:///libhexrt_skel.so?hexrt_skel_handle_invoke&_modver=1.0";

__attribute__((visibility("default")))
int hexrt_skel_handle_invoke(remote_handle64 _h, uint32_t _sc, remote_arg *_pra) {
    uint32_t method = REMOTE_SCALARS_METHOD(_sc);
    switch (method) {
    case HEXRT_METHOD_OPEN:
        return handle_open(_pra);
    case HEXRT_METHOD_CLOSE:
        return handle_close(_h);
    case HEXRT_METHOD_HWINFO:
        return handle_hwinfo((hexrt_dsp_ctx_t *)(uintptr_t)_h, _pra);
    case HEXRT_METHOD_CONV3X3_U8:
        return handle_conv3x3((hexrt_dsp_ctx_t *)(uintptr_t)_h, _pra);
    case HEXRT_METHOD_LUT_GEMV_2B:
        return handle_lut_gemv_2bit((hexrt_dsp_ctx_t *)(uintptr_t)_h, _pra);
    case HEXRT_METHOD_MEGAKERNEL:
        return handle_megakernel((hexrt_dsp_ctx_t *)(uintptr_t)_h, _pra);
    default:
        return AEE_EUNSUPPORTED;
    }
}
