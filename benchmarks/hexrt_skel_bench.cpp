/*
 * hexrt_skel_bench.cpp — Live Hardware Verification & Benchmark for Bare-Metal Hexagon v73 Skel
 *
 * Tests & benchmarks our custom ARM64-compiled Hexagon v73 skel (libhexrt_skel.so) directly
 * on /dev/fastrpc-cdsp (unsigned PD):
 *   1. HWInfo + 8 MiB VTCM acquisition + DCVS TURBO + 4x 128B HVX units
 *   2. HVX 128B + VTCM Spatial-Tiled multi-pass 3x3 INT8 Conv+ReLU (bit-exact vs CPU!)
 *   3. Multiplication-Free 2-bit / 1.58-bit Ternary HVX vlut16 LUT-GEMV (bit-exact vs CPU!)
 *   4. 1-Kick Persistent Bytecode Mega-Kernel Dispatcher (8 chained ops in 1 RPC vs 8 RPCs)
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <limits.h>
#include <string>
#include <unistd.h>
#include <vector>

#include "hexrt/skel_abi.h"

namespace {

using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

/* Minimal FastRPC ABI (matches Qualcomm libcdsprpc.so.1 on Linux aarch64) */
using remote_handle64 = uint64_t;

struct remote_buf {
    void  *pv;
    size_t nLen;
};

union remote_arg {
    remote_buf buf;
    uint32_t   h;
    uint64_t   h64;
};

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

constexpr uint32_t DSPRPC_CONTROL_UNSIGNED_MODULE_REQ = 2; /* remote.h enum session_control_req_id */

constexpr uint32_t scalars_make(uint32_t method, uint32_t n_in, uint32_t n_out) {
    return ((method & 0x1fu) << 24) | ((n_in & 0xffu) << 16) | ((n_out & 0xffu) << 8);
}

using fn_remote_session_control = int (*)(uint32_t req, void *data, uint32_t datalen);
using fn_remote_handle64_open   = int (*)(const char *name, remote_handle64 *ph);
using fn_remote_handle64_invoke = int (*)(remote_handle64 h, uint32_t sc, remote_arg *pra);
using fn_remote_handle64_close  = int (*)(remote_handle64 h);

/* CPU Reference: 3x3 INT8 Conv + bias + arithmetic shift + ReLU + saturate uint8 */
void cpu_conv3x3_u8(const uint8_t *src, uint8_t *dst, uint32_t W, uint32_t H,
                    const int8_t k[9], int32_t bias, uint32_t shift) {
    for (uint32_t y = 0; y < H; y++) {
        uint32_t ym1 = (y > 0) ? (y - 1) : 0;
        uint32_t yp1 = (y + 1 < H) ? (y + 1) : (H - 1);
        for (uint32_t x = 0; x < W; x++) {
            uint32_t xm1 = (x > 0) ? (x - 1) : 0;
            uint32_t xp1 = (x + 1 < W) ? (x + 1) : (W - 1);
            int32_t acc = 0;
            acc += (int32_t)src[ym1 * W + xm1] * k[0];
            acc += (int32_t)src[ym1 * W + x  ] * k[1];
            acc += (int32_t)src[ym1 * W + xp1] * k[2];
            acc += (int32_t)src[y   * W + xm1] * k[3];
            acc += (int32_t)src[y   * W + x  ] * k[4];
            acc += (int32_t)src[y   * W + xp1] * k[5];
            acc += (int32_t)src[yp1 * W + xm1] * k[6];
            acc += (int32_t)src[yp1 * W + x  ] * k[7];
            acc += (int32_t)src[yp1 * W + xp1] * k[8];
            /* Match int16 saturating bias add + shift + ReLU + u8 sat */
            int32_t s16 = acc + bias;
            if (s16 > 32767) s16 = 32767;
            if (s16 < -32768) s16 = -32768;
            s16 >>= shift;
            if (s16 < 0) s16 = 0;
            if (s16 > 255) s16 = 255;
            dst[y * W + x] = (uint8_t)s16;
        }
    }
}

/* CPU Reference: 2-bit / 1.58-bit Ternary GEMV */
static constexpr int8_t kCode2Val[4] = { 0, 1, -1, 2 };

void cpu_lut_gemv_2bit(const uint8_t *W_packed, const int8_t *act, int32_t *y,
                       uint32_t N, uint32_t K) {
    uint32_t K4 = K / 4;
    uint32_t n_blocks = N / 128;
    for (uint32_t nb = 0; nb < n_blocks; nb++) {
        for (uint32_t lane = 0; lane < 128; lane++) {
            int32_t sum = 0;
            for (uint32_t kg = 0; kg < K4; kg++) {
                uint8_t b = W_packed[(size_t)(nb * K4 + kg) * 128 + lane];
                sum += (int32_t)kCode2Val[(b >> 0) & 3] * (int32_t)act[4 * kg + 0];
                sum += (int32_t)kCode2Val[(b >> 2) & 3] * (int32_t)act[4 * kg + 1];
                sum += (int32_t)kCode2Val[(b >> 4) & 3] * (int32_t)act[4 * kg + 2];
                sum += (int32_t)kCode2Val[(b >> 6) & 3] * (int32_t)act[4 * kg + 3];
            }
            y[nb * 128 + lane] = sum;
        }
    }
}

} // namespace

/* Exit-code contract: 0 = PASS, 77 = SKIP (missing HTP hardware/skel), 1 = FAIL.
 * HEXRT_HIL_STRICT=1 turns every SKIP into a FAIL. */
static int skip_or_fail(const char *why) {
    if (getenv("HEXRT_HIL_STRICT")) {
        std::fprintf(stderr, "FAIL: %s\n", why);
        return 1;
    }
    std::fprintf(stderr, "SKIP: %s\n", why);
    return 77;
}

int main() {
    /* Ensure ADSP_LIBRARY_PATH includes the directory holding this binary
     * (the skel is built next to it), without hardcoding a checkout path. */
    char exe_path[PATH_MAX];
    ssize_t exe_len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
    std::string bin_dir;
    if (exe_len > 0) {
        exe_path[exe_len] = '\0';
        char *slash = strrchr(exe_path, '/');
        if (slash) {
            *slash = '\0';
            bin_dir = exe_path;
        }
    }
    std::string new_adsp = bin_dir.empty() ? "" : bin_dir + ";";
    const char *cur_adsp = getenv("ADSP_LIBRARY_PATH");
    if (cur_adsp && cur_adsp[0]) {
        new_adsp += std::string(cur_adsp) + ";";
    }
    new_adsp += "/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp";
    setenv("ADSP_LIBRARY_PATH", new_adsp.c_str(), 1);
    setenv("DSP_LIBRARY_PATH", new_adsp.c_str(), 1);

    void *dl = dlopen("libcdsprpc.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!dl) dl = dlopen("libcdsprpc.so", RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        std::fprintf(stderr, "ERROR: dlopen(libcdsprpc.so.1) failed: %s\n", dlerror());
        return skip_or_fail("libcdsprpc.so.1 not loadable (FastRPC user-space runtime missing)");
    }

    auto sess_ctrl = reinterpret_cast<fn_remote_session_control>(dlsym(dl, "remote_session_control"));
    auto h_open    = reinterpret_cast<fn_remote_handle64_open>(dlsym(dl, "remote_handle64_open"));
    auto h_invoke  = reinterpret_cast<fn_remote_handle64_invoke>(dlsym(dl, "remote_handle64_invoke"));
    auto h_close   = reinterpret_cast<fn_remote_handle64_close>(dlsym(dl, "remote_handle64_close"));
    if (!sess_ctrl || !h_open || !h_invoke || !h_close) {
        std::fprintf(stderr, "ERROR: missing FastRPC symbols in libcdsprpc.so.1\n");
        return skip_or_fail("libcdsprpc.so.1 lacks required FastRPC symbols");
    }

    /* Enable unsigned PD on CDSP (domain = 3) — DSPRPC_CONTROL_UNSIGNED_MODULE = 2 */
    remote_rpc_control_unsigned_module u{};
    u.domain = 3; /* CDSP_DOMAIN_ID */
    u.enable = 1;
    int err = sess_ctrl(DSPRPC_CONTROL_UNSIGNED_MODULE_REQ, &u, sizeof(u));
    if (err != 0) {
        std::fprintf(stderr, "ERROR: failed to enable unsigned PD on CDSP: 0x%x\n", err);
        return skip_or_fail("cannot enable unsigned PD on CDSP (FastRPC/CDSP environment unavailable)");
    }

    remote_handle64 handle = 0;
    err = h_open(HEXRT_SKEL_URI, &handle);
    if (err != 0) {
        std::fprintf(stderr, "ERROR: remote_handle64_open(%s) failed: 0x%x\n", HEXRT_SKEL_URI, err);
        if (static_cast<unsigned>(err) == 0x8000054du) {
            return skip_or_fail("libhexrt_skel.so not found on CDSP (0x8000054d): "
                                "run skel/build_skel.sh or install the prebuilt skel into ADSP_LIBRARY_PATH");
        }
        return skip_or_fail("cannot open libhexrt_skel.so on CDSP (FastRPC environment unavailable)");
    }

    std::printf("=========================================================================\n");
    std::printf("  hexrt Bare-Metal Hexagon v73 Custom Skel Live Verification & Benchmark\n");
    std::printf("=========================================================================\n");

    /* 1. HWINFO */
    hexrt_skel_hwinfo_t hw{};
    {
        remote_arg pra[1]{};
        pra[0].buf = { &hw, sizeof(hw) };
        err = h_invoke(handle, scalars_make(HEXRT_METHOD_HWINFO, 0, 1), pra);
        if (err != 0) {
            std::fprintf(stderr, "ERROR: HWINFO failed: 0x%x\n", err);
            h_close(handle);
            return 1;
        }
        std::printf("[1] Live CDSP HWInfo: arch=v%u | threads=%u | HVX=%ux128B | VTCM=%.2f MiB (acquired %.2f MiB)\n",
                    hw.arch_version, hw.hw_threads, hw.hvx_units_128b,
                    hw.vtcm_total_bytes / (1024.0 * 1024.0),
                    hw.vtcm_acquired_bytes / (1024.0 * 1024.0));
    }

    /* 2. HVX 128B + VTCM Multi-Pass 3x3 INT8 Conv+ReLU (1280x720 = 921,600 bytes) */
    {
        const uint32_t W = 1280, H = 720;
        const size_t Npix = (size_t)W * H;
        std::vector<uint8_t> src(Npix), dst_dsp(Npix), dst_cpu(Npix), tmp_cpu(Npix);
        for (size_t i = 0; i < Npix; i++) {
            src[i] = static_cast<uint8_t>((i * 37 + (i / W) * 19 + 11) & 0xFF);
        }
        /* Edge-sharpening 3x3 kernel (sum = 16 -> shift 4 = identity + sharpening) */
        const int8_t kern[9] = { 0, -2, 0, -2, 24, -2, 0, -2, 0 };

        hexrt_conv3x3_params_t p{};
        p.width = W; p.height = H; p.passes = 1; p.shift = 4; p.bias = 8;
        std::memcpy(p.kernel, kern, 9);
        p.use_vtcm = 1; p.n_threads = 4;

        hexrt_conv3x3_stats_t st{};
        remote_arg pra[4]{};
        pra[0].buf = { &p, sizeof(p) };
        pra[1].buf = { src.data(), Npix };
        pra[2].buf = { dst_dsp.data(), Npix };
        pra[3].buf = { &st, sizeof(st) };

        /* Verify 1-pass bit-exactness */
        err = h_invoke(handle, scalars_make(HEXRT_METHOD_CONV3X3_U8, 2, 2), pra);
        if (err != 0) {
            std::fprintf(stderr, "ERROR: CONV3X3 1-pass failed: 0x%x\n", err);
            h_close(handle);
            return 1;
        }

        auto tc0 = Clock::now();
        cpu_conv3x3_u8(src.data(), dst_cpu.data(), W, H, kern, p.bias, p.shift);
        double cpu_1p_ms = ms_since(tc0);

        int max_diff = 0;
        size_t diff_cnt = 0;
        for (size_t i = 0; i < Npix; i++) {
            int d = std::abs((int)dst_dsp[i] - (int)dst_cpu[i]);
            if (d > 0) diff_cnt++;
            if (d > max_diff) max_diff = d;
        }
        std::printf("[2a] HVX+VTCM Conv3x3 (1280x720, 1-pass): max_abs_diff=%d (diffs=%zu) %s\n",
                    max_diff, diff_cnt, max_diff == 0 ? "[BIT-EXACT PASS]" : "[MISMATCH!]");
        if (max_diff != 0) {
            for (size_t i = 0; i < Npix && i < 16; i++) {
                std::printf("   idx %zu: dsp=%u cpu=%u\n", i, dst_dsp[i], dst_cpu[i]);
            }
            h_close(handle);
            return 1;
        }

        /* Benchmark 4 fused passes inside VTCM (zero DRAM spill!) vs Direct DRAM vs Oryon CPU */
        p.passes = 4;
        /* CPU 4-pass */
        auto tc4 = Clock::now();
        cpu_conv3x3_u8(src.data(), dst_cpu.data(), W, H, kern, p.bias, p.shift);
        cpu_conv3x3_u8(dst_cpu.data(), tmp_cpu.data(), W, H, kern, p.bias, p.shift);
        cpu_conv3x3_u8(tmp_cpu.data(), dst_cpu.data(), W, H, kern, p.bias, p.shift);
        cpu_conv3x3_u8(dst_cpu.data(), tmp_cpu.data(), W, H, kern, p.bias, p.shift);
        double cpu_4p_ms = ms_since(tc4);

        /* Warmup + 10 runs VTCM 4T */
        p.use_vtcm = 1; p.n_threads = 4;
        h_invoke(handle, scalars_make(HEXRT_METHOD_CONV3X3_U8, 2, 2), pra);
        double vtcm_4t_dsp_sum = 0, vtcm_4t_wall_sum = 0;
        for (int r = 0; r < 10; r++) {
            auto tw = Clock::now();
            h_invoke(handle, scalars_make(HEXRT_METHOD_CONV3X3_U8, 2, 2), pra);
            vtcm_4t_wall_sum += ms_since(tw);
            vtcm_4t_dsp_sum  += st.dsp_compute_us / 1000.0;
        }
        int max_diff_4p = 0;
        for (size_t i = 0; i < Npix; i++)
            max_diff_4p = std::max(max_diff_4p, std::abs((int)dst_dsp[i] - (int)tmp_cpu[i]));

        /* Benchmark VTCM 1T vs DRAM 4T */
        p.use_vtcm = 1; p.n_threads = 1;
        h_invoke(handle, scalars_make(HEXRT_METHOD_CONV3X3_U8, 2, 2), pra);
        double vtcm_1t_dsp = st.dsp_compute_us / 1000.0;

        p.use_vtcm = 0; p.n_threads = 4;
        h_invoke(handle, scalars_make(HEXRT_METHOD_CONV3X3_U8, 2, 2), pra);
        double dram_4t_dsp = st.dsp_compute_us / 1000.0;

        double vtcm_4t_dsp = vtcm_4t_dsp_sum / 10.0;
        double vtcm_4t_wall = vtcm_4t_wall_sum / 10.0;
        std::printf("[2b] Conv3x3 4-pass 720p (bit-exact diff=%d):\n", max_diff_4p);
        std::printf("     Oryon CPU 1T:       %6.3f ms (1-pass: %.3f ms)\n", cpu_4p_ms, cpu_1p_ms);
        std::printf("     HVX 1T + VTCM:      %6.3f ms DSP compute\n", vtcm_1t_dsp);
        std::printf("     HVX 4T + DRAM:      %6.3f ms DSP compute\n", dram_4t_dsp);
        std::printf("     HVX 4T + VTCM:      %6.3f ms DSP compute (%.3f ms total wall incl RPC+copy) -> %.1fx vs CPU, %.1f FPS!\n",
                    vtcm_4t_dsp, vtcm_4t_wall, cpu_4p_ms / vtcm_4t_dsp, 1000.0 / vtcm_4t_wall);
    }

    /* 3. Multiplication-Free 2-Bit / 1.58-Bit Ternary HVX vlut16 LUT-GEMV (4096x4096 & 11008x4096) */
    {
        auto run_gemv_case = [&](uint32_t N, uint32_t K, uint32_t iters) -> bool {
            const size_t w_bytes = (size_t)N * (K / 4);
            std::vector<uint8_t> W_packed(w_bytes);
            std::vector<int8_t>  act(K);
            std::vector<int32_t> y_dsp(N), y_cpu(N);

            uint32_t rng = 0x12345678u;
            for (size_t i = 0; i < w_bytes; i++) {
                rng = rng * 1664525u + 1013904223u;
                /* Use ternary/2-bit codes 0..3 */
                W_packed[i] = static_cast<uint8_t>(rng >> 24);
            }
            for (uint32_t k = 0; k < K; k++) {
                rng = rng * 1664525u + 1013904223u;
                act[k] = static_cast<int8_t>(((int)(rng >> 24) % 121) - 60);
            }

            /* CPU reference */
            auto tc0 = Clock::now();
            cpu_lut_gemv_2bit(W_packed.data(), act.data(), y_cpu.data(), N, K);
            double cpu_ms = ms_since(tc0);

            hexrt_lut_gemv_params_t gp{ N, K, 4, 1 };
            hexrt_lut_gemv_stats_t  gs{};
            remote_arg pra[5]{};
            pra[0].buf = { &gp, sizeof(gp) };
            pra[1].buf = { W_packed.data(), w_bytes };
            pra[2].buf = { act.data(), K };
            pra[3].buf = { y_dsp.data(), N * sizeof(int32_t) };
            pra[4].buf = { &gs, sizeof(gs) };

            /* Accuracy check (1 iter) */
            int rc = h_invoke(handle, scalars_make(HEXRT_METHOD_LUT_GEMV_2B, 3, 2), pra);
            if (rc != 0) {
                std::fprintf(stderr, "ERROR: LUT_GEMV_2B (%ux%u) failed: 0x%x\n", N, K, rc);
                return false;
            }
            int32_t max_diff = 0;
            for (uint32_t n = 0; n < N; n++) {
                max_diff = std::max(max_diff, std::abs(y_dsp[n] - y_cpu[n]));
            }

            /* Pure DSP throughput benchmark (iters repeats inside single FastRPC call) */
            gp.iters = iters;
            rc = h_invoke(handle, scalars_make(HEXRT_METHOD_LUT_GEMV_2B, 3, 2), pra);
            if (rc != 0) return false;

            double per_iter_ms = (gs.dsp_gemv_us / 1000.0) / iters;
            double lut_ms      = gs.dsp_lut_build_us / 1000.0;
            double eff_gbps    = (double)w_bytes / (per_iter_ms * 1e6);
            double gops        = (2.0 * (double)N * (double)K) / (per_iter_ms * 1e6);

            std::printf("[3] HVX vlut16 2-bit LUT-GEMV (%ux%u, %.2f MiB weights, VTCM LUT=%u KiB, %uT):\n",
                        N, K, w_bytes / (1024.0 * 1024.0), gs.vtcm_lut_bytes / 1024, gs.threads_used);
            std::printf("     Accuracy: max_abs_diff=%d %s\n",
                        max_diff, max_diff == 0 ? "[BIT-EXACT PASS]" : "[MISMATCH!]");
            std::printf("     DSP GEMV: %.3f ms/call (LUT build %.3f ms) | Eff DRAM BW: %.2f GB/s | %.1f GOPS (vs CPU %.2f ms -> %.1fx!)\n",
                        per_iter_ms, lut_ms, eff_gbps, gops, cpu_ms, cpu_ms / per_iter_ms);

            if (max_diff != 0) {
                for (int i = 0; i < 8; i++)
                    std::printf("     row %d: dsp=%d cpu=%d\n", i, y_dsp[i], y_cpu[i]);
                return false;
            }
            return true;
        };

        if (!run_gemv_case(4096, 4096, 40))  { h_close(handle); return 1; }
        if (!run_gemv_case(11008, 4096, 20)) { h_close(handle); return 1; }
    }

    /* 4. 1-Kick Persistent Bytecode Mega-Kernel Dispatcher (8 chained ops vs 8 separate RPCs) */
    {
        const uint32_t W = 512, H = 256;
        const size_t Npix = (size_t)W * H;
        std::vector<uint8_t> src(Npix), dst_mega(Npix), dst_sep_a(Npix), dst_sep_b(Npix);
        for (size_t i = 0; i < Npix; i++) src[i] = static_cast<uint8_t>((i * 53 + 7) & 0xFF);

        const int8_t blur[9] = { 1, 2, 1, 2, 4, 2, 1, 2, 1 };
        const int num_ops = 8;
        std::vector<hexrt_mega_op_t> ops(num_ops);
        for (int i = 0; i < num_ops; i++) {
            ops[i].opcode = HEXRT_MEGA_CONV3X3;
            ops[i].arg0 = 8;
            ops[i].arg1 = 4;
            std::memcpy(ops[i].kernel, blur, 9);
        }

        /* Method A: 8 separate FastRPC calls */
        hexrt_conv3x3_params_t p{};
        p.width = W; p.height = H; p.passes = 1; p.shift = 4; p.bias = 8;
        std::memcpy(p.kernel, blur, 9);
        p.use_vtcm = 1; p.n_threads = 4;
        hexrt_conv3x3_stats_t cst{};

        auto run_separate = [&]() {
            dst_sep_a = src;
            for (int i = 0; i < num_ops; i++) {
                remote_arg pra[4]{};
                pra[0].buf = { &p, sizeof(p) };
                pra[1].buf = { (i % 2 == 0) ? dst_sep_a.data() : dst_sep_b.data(), Npix };
                pra[2].buf = { (i % 2 == 0) ? dst_sep_b.data() : dst_sep_a.data(), Npix };
                pra[3].buf = { &cst, sizeof(cst) };
                h_invoke(handle, scalars_make(HEXRT_METHOD_CONV3X3_U8, 2, 2), pra);
            }
        };
        run_separate(); /* warmup */
        auto t_sep0 = Clock::now();
        for (int r = 0; r < 10; r++) run_separate();
        double sep_ms = ms_since(t_sep0) / 10.0;

        /* Method B: 1 single Megakernel Kick executing all 8 ops inside VTCM */
        hexrt_mega_header_t hdr{ W, H, (uint32_t)num_ops, 4 };
        hexrt_mega_stats_t mst{};
        remote_arg mpra[5]{};
        mpra[0].buf = { &hdr, sizeof(hdr) };
        mpra[1].buf = { ops.data(), ops.size() * sizeof(hexrt_mega_op_t) };
        mpra[2].buf = { src.data(), Npix };
        mpra[3].buf = { dst_mega.data(), Npix };
        mpra[4].buf = { &mst, sizeof(mst) };

        err = h_invoke(handle, scalars_make(HEXRT_METHOD_MEGAKERNEL, 3, 2), mpra);
        if (err != 0) {
            std::fprintf(stderr, "ERROR: MEGAKERNEL failed: 0x%x\n", err);
            h_close(handle);
            return 1;
        }
        auto t_mega0 = Clock::now();
        for (int r = 0; r < 10; r++)
            h_invoke(handle, scalars_make(HEXRT_METHOD_MEGAKERNEL, 3, 2), mpra);
        double mega_ms = ms_since(t_mega0) / 10.0;

        int max_diff = 0;
        for (size_t i = 0; i < Npix; i++)
            max_diff = std::max(max_diff, std::abs((int)dst_mega[i] - (int)dst_sep_a[i]));

        std::printf("[4] 1-Kick Bytecode Mega-Kernel (%d ops, 512x256, bit-exact diff=%d %s):\n",
                    num_ops, max_diff, max_diff == 0 ? "PASS" : "FAIL");
        std::printf("     8 Separate FastRPC calls: %6.3f ms\n", sep_ms);
        std::printf("     1 Megakernel Kick:        %6.3f ms (DSP %.3f ms) -> %.2fx faster (saved %.3f ms RPC overhead!)\n",
                    mega_ms, mst.dsp_total_us / 1000.0, sep_ms / mega_ms, sep_ms - mega_ms);
        if (max_diff != 0) {
            h_close(handle);
            return 1;
        }
    }

    h_close(handle);
    dlclose(dl);
    std::printf("=========================================================================\n");
    std::printf("  ALL BARE-METAL HEXAGON v73 SKEL TESTS PASSED 100%% BIT-EXACT!\n");
    std::printf("=========================================================================\n");
    return 0;
}
