/*
 * test_hex_llm.cpp — Hardware Verification Suite for Bare-Metal Hexagon v73 LLM Skel
 *
 * Tests every single HVX 128B bare-metal kernel and the 1-kick full-model Transformer
 * forward pass on live /dev/fastrpc-cdsp hardware against an independent CPU FP32 reference:
 *   1. HWInfo + VTCM + Persistent DMA-BUF multi-bank HAP_mmap
 *   2. HVX RMSNorm
 *   3. HVX RoPE (both NeoX half-split and Normal interleaved)
 *   4. HVX ReLU^2-GLU (BitNet) & SwiGLU (Llama/Qwen)
 *   5. HVX vlut16 1.58-bit / 2-bit GEMV (+ fused dequant & residual add + HVX LUT build timing)
 *   6. HVX Q8_0 vrmpy GEMV (lm_head)
 *   7. HVX GQA Attention over shuffled FP16 KV cache
 *   8. Full 2-layer 1-kick Transformer forward pass (BitNet + Llama modes, prefill + KV decode)
 */

#include "hexrt/core.h"
#include "hexrt/llm_abi.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace {

using remote_handle64 = uint64_t;
struct remote_buf { void *pv; size_t nLen; };
union remote_arg { remote_buf buf; uint32_t h; uint64_t h64; };

constexpr uint32_t scalars_make(uint32_t m, uint32_t ni, uint32_t no) {
    return ((m & 0x1fu) << 24) | ((ni & 0xffu) << 16) | ((no & 0xffu) << 8);
}

using fn_invoke = int (*)(remote_handle64, uint32_t, remote_arg *);

struct Rng {
    uint32_t s = 0x13579BDFu;
    uint32_t next_u32() { s = s * 1664525u + 1013904223u; return s; }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        float u = (float)(next_u32() >> 8) / (float)(1u << 24);
        return lo + u * (hi - lo);
    }
};

static constexpr int8_t kCode2Val[4] = { 0, 1, -1, 2 };

void cpu_rmsnorm(const float *x, const float *w, float *y, uint32_t dim, float eps) {
    double ss = 0.0;
    for (uint32_t i = 0; i < dim; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / std::sqrt((float)(ss / dim) + eps);
    for (uint32_t i = 0; i < dim; i++) y[i] = x[i] * inv * w[i];
}

float cpu_quant_act_i8(const float *x, int8_t *q, uint32_t K) {
    float mx = 0.0f;
    for (uint32_t i = 0; i < K; i++) mx = std::max(mx, std::fabs(x[i]));
    float gamma = std::max(mx, 1e-5f);
    float inv = 127.0f / gamma;
    for (uint32_t i = 0; i < K; i++) {
        float v = std::clamp(x[i] * inv, -128.0f, 127.0f);
        int iv = (int)std::round(v);
        q[i] = (int8_t)std::clamp(iv, -128, 127);
    }
    return gamma / 127.0f;
}

void cpu_lut_gemv_2b(const uint8_t *W, const float *row_scales, const float *act,
                     float *y, uint32_t N, uint32_t K, bool add_res) {
    std::vector<int8_t> ai8(K);
    float act_s = cpu_quant_act_i8(act, ai8.data(), K);
    uint32_t K4 = K / 4;
    uint32_t nblk = N / 128;
    for (uint32_t nb = 0; nb < nblk; nb++) {
        for (uint32_t lane = 0; lane < 128; lane++) {
            int32_t acc = 0;
            for (uint32_t kg = 0; kg < K4; kg++) {
                uint8_t b = W[(size_t)(nb * K4 + kg) * 128 + lane];
                acc += (int32_t)kCode2Val[(b >> 0) & 3] * ai8[4 * kg + 0];
                acc += (int32_t)kCode2Val[(b >> 2) & 3] * ai8[4 * kg + 1];
                acc += (int32_t)kCode2Val[(b >> 4) & 3] * ai8[4 * kg + 2];
                acc += (int32_t)kCode2Val[(b >> 6) & 3] * ai8[4 * kg + 3];
            }
            uint32_t row = nb * 128 + lane;
            float val = (float)acc * act_s * row_scales[row];
            y[row] = add_res ? (y[row] + val) : val;
        }
    }
}

void cpu_q8_gemv(const int8_t *W_q8, const float *row_scales, const float *act,
                 float *y, uint32_t N, uint32_t K) {
    std::vector<int8_t> ai8(K);
    float act_s = cpu_quant_act_i8(act, ai8.data(), K);
    uint32_t K4 = K / 4;
    uint32_t nblk = N / 32;
    for (uint32_t nb = 0; nb < nblk; nb++) {
        for (uint32_t lane = 0; lane < 32; lane++) {
            int32_t acc = 0;
            for (uint32_t kg = 0; kg < K4; kg++) {
                const int8_t *w4 = W_q8 + (size_t)(nb * K4 + kg) * 128 + lane * 4;
                for (int j = 0; j < 4; j++) acc += (int32_t)w4[j] * ai8[4 * kg + j];
            }
            uint32_t row = nb * 32 + lane;
            y[row] = (float)acc * act_s * row_scales[row];
        }
    }
}

void cpu_rope(float *x, const float *cs, uint32_t n_heads, uint32_t head_dim, bool neox) {
    uint32_t half = head_dim / 2;
    const float *c = cs;
    const float *s = cs + half;
    for (uint32_t h = 0; h < n_heads; h++) {
        float *p = x + (size_t)h * head_dim;
        for (uint32_t j = 0; j < half; j++) {
            if (neox) {
                float x0 = p[j], x1 = p[j + half];
                p[j]        = x0 * c[j] - x1 * s[j];
                p[j + half] = x1 * c[j] + x0 * s[j];
            } else {
                float x0 = p[2 * j], x1 = p[2 * j + 1];
                p[2 * j]     = x0 * c[j] - x1 * s[j];
                p[2 * j + 1] = x1 * c[j] + x0 * s[j];
            }
        }
    }
}

void cpu_gqa_attn(const float *q, const float *k_seq, const float *v_seq, float *out,
                  uint32_t nh, uint32_t nkv, uint32_t hd, uint32_t sl) {
    uint32_t ratio = nh / nkv;
    uint32_t kvdim = nkv * hd;
    float scale = 1.0f / std::sqrt((float)hd);
    std::vector<float> scores(sl);
    for (uint32_t h = 0; h < nh; h++) {
        uint32_t kvh = h / ratio;
        const float *qh = q + (size_t)h * hd;
        float mx = -1e30f;
        for (uint32_t t = 0; t < sl; t++) {
            const float *kh = k_seq + (size_t)t * kvdim + (size_t)kvh * hd;
            double dot = 0.0;
            for (uint32_t d = 0; d < hd; d++) dot += (double)qh[d] * kh[d];
            scores[t] = (float)(dot * scale);
            mx = std::max(mx, scores[t]);
        }
        double sum = 0.0;
        for (uint32_t t = 0; t < sl; t++) { scores[t] = std::exp(scores[t] - mx); sum += scores[t]; }
        for (uint32_t t = 0; t < sl; t++) scores[t] /= (float)sum;

        float *oh = out + (size_t)h * hd;
        std::fill(oh, oh + hd, 0.0f);
        for (uint32_t t = 0; t < sl; t++) {
            const float *vh = v_seq + (size_t)t * kvdim + (size_t)kvh * hd;
            for (uint32_t d = 0; d < hd; d++) oh[d] += scores[t] * vh[d];
        }
    }
}

void cpu_q4_gemv(const uint8_t *w, const float *x, float *y, uint32_t N, uint32_t K, bool add) {
    const uint32_t n_nb = N / 128, n_kt = K / 32;
    const size_t tile_bytes = 2560;
    std::vector<int8_t> qa(K);
    std::vector<float> qas(n_kt);
    for (uint32_t kt = 0; kt < n_kt; kt++) {
        float am = 0.0f;
        for (uint32_t c = 0; c < 32; c++) am = std::max(am, std::fabs(x[kt * 32 + c]));
        qas[kt] = (am > 1e-8f) ? (am / 127.0f) : 0.0f;
        float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        for (uint32_t c = 0; c < 32; c++) {
            int q = (int)std::lrint(std::max(-127.0f, std::min(127.0f, x[kt * 32 + c] * inv)));
            qa[kt * 32 + c] = (int8_t)q;
        }
    }
    if (!add) std::fill(y, y + N, 0.0f);
    for (uint32_t nb = 0; nb < n_nb; nb++) {
        for (uint32_t kt = 0; kt < n_kt; kt++) {
            const uint8_t *tile = w + ((size_t)nb * n_kt + kt) * tile_bytes;
            const float *sc = reinterpret_cast<const float *>(tile + 2048);
            for (uint32_t sb = 0; sb < 4; sb++) {
                for (uint32_t r = 0; r < 32; r++) {
                    int32_t acc = 0;
                    for (uint32_t g = 0; g < 4; g++) {
                        const uint8_t *vp = tile + (sb * 4 + g) * 128 + r * 4;
                        for (uint32_t c = 0; c < 4; c++) {
                            int u_lo = (int)(vp[c] & 0x0Fu) - 8;
                            int u_hi = (int)(vp[c] >> 4) - 8;
                            acc += u_lo * (int)qa[kt * 32 + g * 8 + c];
                            acc += u_hi * (int)qa[kt * 32 + g * 8 + 4 + c];
                        }
                    }
                    uint32_t row = nb * 128 + sb * 32 + r;
                    y[row] += (float)acc * sc[sb * 32 + r] * qas[kt];
                }
            }
        }
    }
}

void build_rope_table(float *tbl, uint32_t max_seq, uint32_t head_dim, float theta) {
    uint32_t half = head_dim / 2;
    for (uint32_t pos = 0; pos < max_seq; pos++) {
        float *row = tbl + (size_t)pos * head_dim;
        for (uint32_t j = 0; j < half; j++) {
            double freq = 1.0 / std::pow((double)theta, (2.0 * j) / (double)head_dim);
            double ang  = (double)pos * freq;
            row[j]        = (float)std::cos(ang);
            row[half + j] = (float)std::sin(ang);
        }
    }
}

float max_abs_diff(const std::vector<float> &a, const std::vector<float> &b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); i++) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

double cosine_sim(const float *a, const float *b, size_t n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; i++) {
        dot += (double)a[i] * b[i];
        na  += (double)a[i] * a[i];
        nb  += (double)b[i] * b[i];
    }
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

size_t align128(size_t n) { return (n + 127u) & ~(size_t)127u; }

/* Exit-code contract: 0 = PASS, 77 = SKIP (missing HTP hardware/skel), 1 = FAIL.
 * HEXRT_HIL_STRICT=1 turns every SKIP into a FAIL. */
int skip_or_fail(const char *why) {
    if (getenv("HEXRT_HIL_STRICT")) {
        std::fprintf(stderr, "FAIL: %s\n", why);
        return 1;
    }
    std::fprintf(stderr, "SKIP: %s\n", why);
    return 77;
}

} // namespace

int main() {
    /* hexrt_cdsp_open() adds the executable's directory to ADSP_LIBRARY_PATH,
     * so the skel built next to this test resolves without a hardcoded path. */

    std::printf("===============================================================================\n");
    std::printf("  hex-llm v2: Bare-Metal Hexagon v73 HVX Kernel & Full-Model Verification\n");
    std::printf("===============================================================================\n");

    hexrt_cdsp_session_t sess{};
    int open_rc = hexrt_cdsp_open(&sess, HEXRT_LLM_SKEL_URI, true);
    if (open_rc != 0) {
        std::fprintf(stderr, "hexrt_cdsp_open(%s) failed: 0x%x\n", HEXRT_LLM_SKEL_URI, open_rc);
        if ((unsigned)open_rc == 0x8000054du) {
            return skip_or_fail("libhexrt_llm_skel.so not found on CDSP (0x8000054d): "
                                "run skel/build_skel.sh or install the prebuilt skel into ADSP_LIBRARY_PATH");
        }
        return skip_or_fail("cannot open CDSP session for LLM skel (FastRPC environment unavailable)");
    }

    void *dl = dlopen("libcdsprpc.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!dl) {
        hexrt_cdsp_close(&sess);
        return skip_or_fail("libcdsprpc.so.1 not loadable (FastRPC user-space runtime missing)");
    }
    auto h_invoke = reinterpret_cast<fn_invoke>(dlsym(dl, "remote_handle64_invoke"));
    if (!h_invoke) { std::fprintf(stderr, "FAIL: dlsym remote_handle64_invoke\n"); return 1; }
    remote_handle64 h = sess.handle;

    /* 1. HWInfo */
    {
        hexrt_llm_hwinfo_t hw{};
        remote_arg pra[1]{};
        pra[0].buf = { &hw, sizeof(hw) };
        int rc = h_invoke(h, scalars_make(HEXRT_LLM_METHOD_HWINFO, 0, 1), pra);
        if (rc != 0 || hw.arch_version < 73) {
            std::fprintf(stderr, "FAIL: HWINFO rc=0x%x arch=%u\n", rc, hw.arch_version);
            return 1;
        }
        std::printf("[1] Live Hexagon v%u LLM Skel: %u threads | %ux128B HVX | VTCM=%.1f/%.1f MiB | max_banks=%u [PASS]\n",
                    hw.arch_version, hw.hw_threads, hw.hvx_units_128b,
                    hw.vtcm_acquired_bytes / (1024.0 * 1024.0),
                    hw.vtcm_total_bytes / (1024.0 * 1024.0), hw.max_banks);
    }

    Rng rng;
    auto run_test_op = [&](hexrt_llm_test_params_t &p,
                           void *in1, size_t l1, void *in2, size_t l2, void *in3, size_t l3,
                           void *out4, size_t l4, hexrt_llm_test_stats_t &st) -> int {
        uint8_t dummy = 0;
        remote_arg pra[6]{};
        pra[0].buf = { &p, sizeof(p) };
        pra[1].buf = { in1 ? in1 : &dummy, l1 ? l1 : 1 };
        pra[2].buf = { in2 ? in2 : &dummy, l2 ? l2 : 1 };
        pra[3].buf = { in3 ? in3 : &dummy, l3 ? l3 : 1 };
        pra[4].buf = { out4 ? out4 : &dummy, l4 ? l4 : 1 };
        pra[5].buf = { &st, sizeof(st) };
        return h_invoke(h, scalars_make(HEXRT_LLM_METHOD_TEST_OP, 4, 2), pra);
    };

    /* 2. HVX RMSNorm */
    {
        const uint32_t dim = 2560;
        std::vector<float> x(dim), w(dim), y_dsp(dim), y_cpu(dim);
        for (uint32_t i = 0; i < dim; i++) { x[i] = rng.next_f32(-3.0f, 3.0f); w[i] = rng.next_f32(0.5f, 1.5f); }
        cpu_rmsnorm(x.data(), w.data(), y_cpu.data(), dim, 1e-5f);

        hexrt_llm_test_params_t p{ HEXRT_LLM_TEST_RMSNORM, dim, 0, 0, 0, 4, 1e-5f, 0.0f };
        hexrt_llm_test_stats_t st{};
        if (run_test_op(p, x.data(), dim * 4, w.data(), dim * 4, nullptr, 0, y_dsp.data(), dim * 4, st) != 0) {
            std::fprintf(stderr, "FAIL: RMSNORM invoke\n"); return 1;
        }
        float diff = max_abs_diff(y_dsp, y_cpu);
        std::printf("[2] HVX RMSNorm (d=%u): max_abs_err=%.2e | dsp=%llu us [%s]\n",
                    dim, diff, (unsigned long long)st.dsp_us, diff < 1e-5f ? "PASS" : "FAIL");
        if (diff >= 1e-5f) return 1;
    }

    /* 3. HVX RoPE (both NeoX and Normal modes) */
    for (int mode = 0; mode < 2; mode++) {
        const uint32_t nh = 20, hd = 128;
        std::vector<float> x(nh * hd), cs(hd), y_dsp(nh * hd), y_cpu(nh * hd);
        for (auto &v : x) v = rng.next_f32(-2.0f, 2.0f);
        std::vector<float> tbl(16 * hd);
        build_rope_table(tbl.data(), 16, hd, 500000.0f);
        std::memcpy(cs.data(), tbl.data() + 7 * hd, hd * 4);
        y_cpu = x;
        cpu_rope(y_cpu.data(), cs.data(), nh, hd, mode == 1);

        hexrt_llm_test_params_t p{ HEXRT_LLM_TEST_ROPE, nh, hd, (uint32_t)mode, 0, 4, 0.0f, 0.0f };
        hexrt_llm_test_stats_t st{};
        if (run_test_op(p, x.data(), x.size() * 4, cs.data(), hd * 4, nullptr, 0, y_dsp.data(), y_dsp.size() * 4, st) != 0) {
            std::fprintf(stderr, "FAIL: ROPE invoke\n"); return 1;
        }
        float diff = max_abs_diff(y_dsp, y_cpu);
        std::printf("[3%c] HVX RoPE (%s, %ux%u): max_abs_err=%.2e | dsp=%llu us [%s]\n",
                    mode == 0 ? 'a' : 'b', mode == 1 ? "NeoX" : "Norm", nh, hd,
                    diff, (unsigned long long)st.dsp_us, diff < 1e-5f ? "PASS" : "FAIL");
        if (diff >= 1e-5f) return 1;
    }

    /* 4. HVX ReLU^2-GLU & SwiGLU */
    for (int is_relu2 = 0; is_relu2 < 2; is_relu2++) {
        const uint32_t dim = 6912;
        std::vector<float> g(dim), u(dim), y_dsp(dim), y_cpu(dim);
        for (uint32_t i = 0; i < dim; i++) { g[i] = rng.next_f32(-5.0f, 5.0f); u[i] = rng.next_f32(-2.0f, 2.0f); }
        for (uint32_t i = 0; i < dim; i++) {
            if (is_relu2) {
                float r = std::max(0.0f, g[i]);
                y_cpu[i] = (r * r) * u[i];
            } else {
                y_cpu[i] = (g[i] / (1.0f + std::exp(-g[i]))) * u[i];
            }
        }
        hexrt_llm_test_params_t p{ is_relu2 ? HEXRT_LLM_TEST_RELU2_MUL : HEXRT_LLM_TEST_SILU_MUL, dim, 0, 0, 0, 4, 0.0f, 0.0f };
        hexrt_llm_test_stats_t st{};
        if (run_test_op(p, g.data(), dim * 4, u.data(), dim * 4, nullptr, 0, y_dsp.data(), dim * 4, st) != 0) {
            std::fprintf(stderr, "FAIL: FFN act invoke\n"); return 1;
        }
        float diff = max_abs_diff(y_dsp, y_cpu);
        std::printf("[4%c] HVX %s (d=%u): max_abs_err=%.2e | dsp=%llu us [%s]\n",
                    is_relu2 ? 'a' : 'b', is_relu2 ? "ReLU^2-GLU" : "SwiGLU", dim,
                    diff, (unsigned long long)st.dsp_us, diff < 1e-4f ? "PASS" : "FAIL");
        if (diff >= 1e-4f) return 1;
    }

    /* 5. HVX vlut16 1.58-bit/2-bit GEMV + Fused Dequant + Residual Add */
    {
        const uint32_t N = 6912, K = 2560;
        const size_t wb = (size_t)N * (K / 4);
        std::vector<uint8_t> W(wb);
        std::vector<float> act(K), sc(N), y_dsp(N), y_cpu(N);
        for (size_t i = 0; i < wb; i++) W[i] = (uint8_t)(rng.next_u32() >> 24);
        for (uint32_t i = 0; i < K; i++) act[i] = rng.next_f32(-2.0f, 2.0f);
        for (uint32_t i = 0; i < N; i++) {
            sc[i] = rng.next_f32(0.01f, 0.08f);
            y_cpu[i] = (float)((int)(i & 15u) - 7) * 0.25f;
        }
        cpu_lut_gemv_2b(W.data(), sc.data(), act.data(), y_cpu.data(), N, K, true);

        hexrt_llm_test_params_t p{ HEXRT_LLM_TEST_LUT_GEMV_F32, N, K, 0, 1 /* add_residual */, 4, 0.0f, 0.0f };
        hexrt_llm_test_stats_t st{};
        if (run_test_op(p, W.data(), wb, act.data(), K * 4, sc.data(), N * 4, y_dsp.data(), N * 4, st) != 0) {
            std::fprintf(stderr, "FAIL: LUT_GEMV_F32 invoke\n"); return 1;
        }
        float diff = max_abs_diff(y_dsp, y_cpu);
        double gbps = (double)wb / (st.dsp_us * 1e3);
        std::printf("[5] HVX vlut16 2-bit GEMV+Residual (%ux%u): max_abs_err=%.2e | LUT=%llu us | GEMV=%llu us (%.1f GB/s) [%s]\n",
                    N, K, diff, (unsigned long long)st.aux_us, (unsigned long long)st.dsp_us, gbps,
                    diff < 2e-3f ? "PASS" : "FAIL");
        if (diff >= 2e-3f) return 1;
    }

    /* 6. HVX Q8_0 vrmpy GEMV (lm_head) */
    {
        const uint32_t N = 4096, K = 2560;
        const size_t wb = (size_t)N * K;
        std::vector<int8_t> W(wb);
        std::vector<float> act(K), sc(N), y_dsp(N), y_cpu(N);
        for (size_t i = 0; i < wb; i++) W[i] = (int8_t)((int)(rng.next_u32() >> 24) - 128);
        for (uint32_t i = 0; i < K; i++) act[i] = rng.next_f32(-1.5f, 1.5f);
        for (uint32_t i = 0; i < N; i++) sc[i] = rng.next_f32(0.001f, 0.01f);
        cpu_q8_gemv(W.data(), sc.data(), act.data(), y_cpu.data(), N, K);

        hexrt_llm_test_params_t p{ HEXRT_LLM_TEST_Q8_GEMV_F32, N, K, 0, 0, 4, 0.0f, 0.0f };
        hexrt_llm_test_stats_t st{};
        if (run_test_op(p, W.data(), wb, act.data(), K * 4, sc.data(), N * 4, y_dsp.data(), N * 4, st) != 0) {
            std::fprintf(stderr, "FAIL: Q8_GEMV_F32 invoke\n"); return 1;
        }
        float diff = max_abs_diff(y_dsp, y_cpu);
        double gbps = (double)wb / (st.dsp_us * 1e3);
        std::printf("[6] HVX Q8_0 vrmpy GEMV (%ux%u): max_abs_err=%.2e | dsp=%llu us (%.1f GB/s) [%s]\n",
                    N, K, diff, (unsigned long long)st.dsp_us, gbps, diff < 5e-3f ? "PASS" : "FAIL");
        if (diff >= 5e-3f) return 1;
    }

    /* 6b. HVX Block-32 Q4_0 (W4A8) GEMV + Residual Add (6912x2560) */
    {
        const uint32_t N = 6912, K = 2560;
        const uint32_t n_nb = N / 128, n_kt = K / 32;
        const size_t tile_bytes = 2560;
        std::vector<uint8_t> W(n_nb * n_kt * tile_bytes, 0);
        std::vector<float> act(K), y_init(N), y_cpu(N), y_dsp(N);
        for (auto &v : act) v = rng.next_f32(-2.0f, 2.0f);
        for (auto &v : y_init) v = rng.next_f32(-1.0f, 1.0f);

        for (uint32_t nb = 0; nb < n_nb; nb++) {
            for (uint32_t kt = 0; kt < n_kt; kt++) {
                uint8_t *tile = W.data() + ((size_t)nb * n_kt + kt) * tile_bytes;
                for (size_t i = 0; i < 2048; i++) tile[i] = (uint8_t)(rng.next_u32() >> 24);
                float *sc = reinterpret_cast<float *>(tile + 2048);
                for (uint32_t r = 0; r < 128; r++) sc[r] = rng.next_f32(0.01f, 0.2f);
            }
        }

        std::vector<int8_t> qa(K);
        std::vector<float> qas(n_kt);
        for (uint32_t kt = 0; kt < n_kt; kt++) {
            float am = 0.0f;
            for (uint32_t c = 0; c < 32; c++) am = std::max(am, std::fabs(act[kt * 32 + c]));
            qas[kt] = (am > 1e-8f) ? (am / 127.0f) : 0.0f;
            float inv = (am > 1e-8f) ? (127.0f / am) : 0.0f;
            for (uint32_t c = 0; c < 32; c++) {
                int q = (int)std::lrint(std::max(-127.0f, std::min(127.0f, act[kt * 32 + c] * inv)));
                qa[kt * 32 + c] = (int8_t)q;
            }
        }
        y_cpu = y_init;
        for (uint32_t nb = 0; nb < n_nb; nb++) {
            for (uint32_t kt = 0; kt < n_kt; kt++) {
                const uint8_t *tile = W.data() + ((size_t)nb * n_kt + kt) * tile_bytes;
                const float *sc = reinterpret_cast<const float *>(tile + 2048);
                for (uint32_t sb = 0; sb < 4; sb++) {
                    for (uint32_t r = 0; r < 32; r++) {
                        int32_t acc = 0;
                        for (uint32_t g = 0; g < 4; g++) {
                            const uint8_t *vp = tile + (sb * 4 + g) * 128 + r * 4;
                            for (uint32_t c = 0; c < 4; c++) {
                                int u_lo = (int)(vp[c] & 0x0Fu) - 8;
                                int u_hi = (int)(vp[c] >> 4) - 8;
                                acc += u_lo * (int)qa[kt * 32 + g * 8 + c];
                                acc += u_hi * (int)qa[kt * 32 + g * 8 + 4 + c];
                            }
                        }
                        y_cpu[nb * 128 + sb * 32 + r] += (float)acc * (sc[sb * 32 + r] * qas[kt]);
                    }
                }
            }
        }

        hexrt_llm_test_params_t p{ HEXRT_LLM_TEST_Q4_GEMV_F32, N, K, 0, 1, 4, 0.0f, 0.0f };
        hexrt_llm_test_stats_t st{};
        if (run_test_op(p, W.data(), W.size(), act.data(), act.size() * 4, y_init.data(), y_init.size() * 4,
                        y_dsp.data(), y_dsp.size() * 4, st) != 0) {
            std::fprintf(stderr, "FAIL: Q4_GEMV invoke\n"); return 1;
        }
        float diff = max_abs_diff(y_dsp, y_cpu);
        double cos = cosine_sim(y_dsp.data(), y_cpu.data(), N);
        double gbps = (double)W.size() / ((double)st.dsp_us * 1e3);
        std::printf("[6b] HVX Q4_0 W4A8 GEMV+Residual (6912x2560): max_abs_err=%.2e | cos=%.6f | quant=%llu us | dsp=%llu us (%.1f GB/s) [%s]\n",
                    diff, cos, (unsigned long long)st.aux_us, (unsigned long long)st.dsp_us, gbps,
                    (diff < 5e-3f && cos > 0.99999) ? "PASS" : "FAIL");
        if (diff >= 5e-3f || cos <= 0.99999) return 1;
    }

    /* 7. HVX GQA Attention over Shuffled FP16 KV Cache */
    {
        const uint32_t nh = 20, nkv = 5, hd = 128, sl = 64;
        std::vector<float> q(nh * hd), kseq(sl * nkv * hd), vseq(sl * nkv * hd), y_dsp(nh * hd), y_cpu(nh * hd);
        for (auto &v : q)    v = rng.next_f32(-1.0f, 1.0f);
        for (auto &v : kseq) v = rng.next_f32(-1.0f, 1.0f);
        for (auto &v : vseq) v = rng.next_f32(-1.0f, 1.0f);
        cpu_gqa_attn(q.data(), kseq.data(), vseq.data(), y_cpu.data(), nh, nkv, hd, sl);

        hexrt_llm_test_params_t p{ HEXRT_LLM_TEST_GQA_ATTN, nh, nkv, hd, sl, 4, 0.0f, 0.0f };
        hexrt_llm_test_stats_t st{};
        if (run_test_op(p, q.data(), q.size() * 4, kseq.data(), kseq.size() * 4, vseq.data(), vseq.size() * 4,
                        y_dsp.data(), y_dsp.size() * 4, st) != 0) {
            std::fprintf(stderr, "FAIL: GQA_ATTN invoke\n"); return 1;
        }
        float diff = max_abs_diff(y_dsp, y_cpu);
        double cos = cosine_sim(y_dsp.data(), y_cpu.data(), y_dsp.size());
        std::printf("[7] HVX GQA Attention (20Q/5KV, hd=%u, seq=%u, FP16 KV): max_abs_err=%.2e | cos=%.6f | dsp=%llu us [%s]\n",
                    hd, sl, diff, cos, (unsigned long long)st.dsp_us, (diff < 5e-3f && cos > 0.9999) ? "PASS" : "FAIL");
        if (diff >= 5e-3f || cos <= 0.9999) return 1;
    }

    /* 7b. HVX GQA Attention Q8_0 KV (20Q/5KV, hd=128, seq=64) */
    {
        const uint32_t nh = 20, nkv = 5, hd = 128, sl = 64;
        std::vector<float> q(nh * hd), kseq(sl * nkv * hd), vseq(sl * nkv * hd), y_dsp(nh * hd), y_cpu(nh * hd);
        for (auto &v : q)    v = rng.next_f32(-1.0f, 1.0f);
        for (auto &v : kseq) v = rng.next_f32(-1.0f, 1.0f);
        for (auto &v : vseq) v = rng.next_f32(-1.0f, 1.0f);
        cpu_gqa_attn(q.data(), kseq.data(), vseq.data(), y_cpu.data(), nh, nkv, hd, sl);

        hexrt_llm_test_params_t p{ HEXRT_LLM_TEST_GQA_ATTN_Q8, nh, nkv, hd, sl, 4, 0.0f, 0.0f };
        hexrt_llm_test_stats_t st{};
        if (run_test_op(p, q.data(), q.size() * 4, kseq.data(), kseq.size() * 4, vseq.data(), vseq.size() * 4,
                        y_dsp.data(), y_dsp.size() * 4, st) != 0) {
            std::fprintf(stderr, "FAIL: GQA_ATTN_Q8 (hd=128) invoke\n"); return 1;
        }
        float diff = max_abs_diff(y_dsp, y_cpu);
        double cos = cosine_sim(y_dsp.data(), y_cpu.data(), y_dsp.size());
        std::printf("[7b] HVX GQA Attention Q8_0 KV (20Q/5KV, hd=%u, seq=%u): max_abs_err=%.2e | cos=%.6f | dsp=%llu us [%s]\n",
                    hd, sl, diff, cos, (unsigned long long)st.dsp_us, (cos > 0.999) ? "PASS" : "FAIL");
        if (cos <= 0.999) return 1;
    }

    /* 7c. HVX GQA Attention Q8_0 KV (32Q/8KV, hd=64, seq=128) */
    {
        const uint32_t nh = 32, nkv = 8, hd = 64, sl = 128;
        std::vector<float> q(nh * hd), kseq(sl * nkv * hd), vseq(sl * nkv * hd), y_dsp(nh * hd), y_cpu(nh * hd);
        for (auto &v : q)    v = rng.next_f32(-1.0f, 1.0f);
        for (auto &v : kseq) v = rng.next_f32(-1.0f, 1.0f);
        for (auto &v : vseq) v = rng.next_f32(-1.0f, 1.0f);
        cpu_gqa_attn(q.data(), kseq.data(), vseq.data(), y_cpu.data(), nh, nkv, hd, sl);

        hexrt_llm_test_params_t p{ HEXRT_LLM_TEST_GQA_ATTN_Q8, nh, nkv, hd, sl, 4, 0.0f, 0.0f };
        hexrt_llm_test_stats_t st{};
        if (run_test_op(p, q.data(), q.size() * 4, kseq.data(), kseq.size() * 4, vseq.data(), vseq.size() * 4,
                        y_dsp.data(), y_dsp.size() * 4, st) != 0) {
            std::fprintf(stderr, "FAIL: GQA_ATTN_Q8 (hd=64) invoke\n"); return 1;
        }
        float diff = max_abs_diff(y_dsp, y_cpu);
        double cos = cosine_sim(y_dsp.data(), y_cpu.data(), y_dsp.size());
        std::printf("[7c] HVX GQA Attention Q8_0 KV (32Q/8KV, hd=%u, seq=%u): max_abs_err=%.2e | cos=%.6f | dsp=%llu us [%s]\n",
                    hd, sl, diff, cos, (unsigned long long)st.dsp_us, (cos > 0.999) ? "PASS" : "FAIL");
        if (cos <= 0.999) return 1;
    }

    /* 8. Full 2-Layer 1-Kick BitNet Transformer via Persistent Multi-Bank DMA-BUF HAP_mmap */
    {
        const uint32_t V = 512, D = 256, NL = 2, NH = 4, NKV = 2, HD = 64, DFF = 512, MAXSEQ = 32;
        const uint32_t QDIM = NH * HD, KVDIM = NKV * HD;

        /* Allocate 2 separate DMA-BUF banks (Bank 0 = weights + embd + rope + logits, Bank 1 = KV cache) */
        hexrt_buf_t bank0{}, bank1{};
        if (hexrt_buf_alloc(&bank0, 8 * 1024 * 1024) != 0 || hexrt_buf_alloc(&bank1, 2 * 1024 * 1024) != 0) {
            std::fprintf(stderr, "FAIL: hexrt_buf_alloc\n"); return 1;
        }
        if (hexrt_buf_map_cdsp(&bank0, 3) != 0 || hexrt_buf_map_cdsp(&bank1, 3) != 0) {
            std::fprintf(stderr, "FAIL: hexrt_buf_map_cdsp\n"); return 1;
        }

        auto map_bank = [&](const hexrt_buf_t &b) -> uint32_t {
            hexrt_llm_map_bank_req_t req{ b.dmabuf_fd, (uint32_t)b.size };
            hexrt_llm_map_bank_resp_t resp{};
            remote_arg pra[2]{};
            pra[0].buf = { &req, sizeof(req) };
            pra[1].buf = { &resp, sizeof(resp) };
            int rc = h_invoke(h, scalars_make(HEXRT_LLM_METHOD_MAP_BANK, 1, 1), pra);
            if (rc != 0) { std::fprintf(stderr, "FAIL: MAP_BANK rc=0x%x\n", rc); std::exit(1); }
            return resp.bank_id;
        };

        uint32_t bid0 = map_bank(bank0);
        uint32_t bid1 = map_bank(bank1);

        uint8_t *p0 = (uint8_t *)bank0.cpu_ptr;
        uint8_t *p1 = (uint8_t *)bank1.cpu_ptr;
        size_t off0 = 0, off1 = 0;

        auto alloc0 = [&](size_t nb, hexrt_llm_buf_ref_t &ref) -> void * {
            off0 = align128(off0);
            ref = { bid0, (uint32_t)off0 };
            void *ptr = p0 + off0;
            off0 += nb;
            return ptr;
        };
        auto alloc1 = [&](size_t nb, hexrt_llm_buf_ref_t &ref) -> void * {
            off1 = align128(off1);
            ref = { bid1, (uint32_t)off1 };
            void *ptr = p1 + off1;
            off1 += nb;
            return ptr;
        };

        hexrt_llm_model_cfg_t cfg{};
        cfg.vocab_size      = V;
        cfg.d_model         = D;
        cfg.n_layers        = NL;
        cfg.n_heads         = NH;
        cfg.n_kv_heads      = NKV;
        cfg.head_dim        = HD;
        cfg.d_ff            = DFF;
        cfg.max_seq         = MAXSEQ;
        cfg.flags           = HEXRT_LLM_FLAG_HAS_SUB_NORM | HEXRT_LLM_FLAG_ACT_RELU2 |
                              HEXRT_LLM_FLAG_ROPE_NEOX | HEXRT_LLM_FLAG_TIED_EMBD;
        cfg.n_threads       = 4;
        cfg.rope_theta      = 500000.0f;
        cfg.rms_norm_eps    = 1e-5f;
        cfg.n_embd_shards   = 2; /* Exercise multi-shard embd/lm_head! */
        cfg.n_lmhead_shards = 2;
        cfg.embd_shard_rows[0]   = cfg.lmhead_shard_rows[0] = V / 2;
        cfg.embd_shard_rows[1]   = cfg.lmhead_shard_rows[1] = V / 2;

        /* Populate sharded Q8_0 tied embd/lm_head */
        int8_t *emb_w[2]; float *emb_s[2];
        for (int s = 0; s < 2; s++) {
            emb_w[s] = (int8_t *)alloc0((size_t)(V / 2) * D, cfg.tok_embd[s]);
            emb_s[s] = (float  *)alloc0((size_t)(V / 2) * 4, cfg.tok_embd_scales[s]);
            cfg.lm_head[s]        = cfg.tok_embd[s];
            cfg.lm_head_scales[s] = cfg.tok_embd_scales[s];
            for (size_t i = 0; i < (size_t)(V / 2) * D; i++) emb_w[s][i] = (int8_t)((int)(rng.next_u32() >> 24) - 128);
            for (uint32_t i = 0; i < V / 2; i++) emb_s[s][i] = rng.next_f32(0.002f, 0.008f);
        }

        float *out_norm   = (float *)alloc0(D * 4, cfg.output_norm);
        float *logits_out = (float *)alloc0(V * 4, cfg.logits_out);
        float *hidden_out = (float *)alloc0(D * 4, cfg.hidden_out);
        float *rope_tbl   = (float *)alloc0((size_t)MAXSEQ * HD * 4, cfg.rope_cos_sin);
        for (uint32_t i = 0; i < D; i++) out_norm[i] = rng.next_f32(0.7f, 1.3f);
        build_rope_table(rope_tbl, MAXSEQ, HD, cfg.rope_theta);

        struct CpuLayer {
            float *an, *asn, *fn, *fsn;
            uint8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd;
            float *sq, *sk, *sv, *so, *sg, *su, *sd;
            std::vector<float> k_cache, v_cache;
        };
        std::vector<CpuLayer> cl(NL);
        std::vector<hexrt_llm_layer_desc_t> descs(NL);

        auto fill_w2 = [&](uint8_t *dst, size_t nb) {
            for (size_t i = 0; i < nb; i++) {
                /* Pure ternary codes {0,1,2} */
                uint8_t b = 0;
                for (int k = 0; k < 4; k++) b |= (uint8_t)((rng.next_u32() % 3u) << (2 * k));
                dst[i] = b;
            }
        };
        auto fill_sc = [&](float *dst, uint32_t n, float sc) {
            for (uint32_t i = 0; i < n; i++) dst[i] = sc;
        };

        for (uint32_t il = 0; il < NL; il++) {
            auto &d = descs[il];
            auto &L = cl[il];
            d.bq = d.bk = d.bv = d.q_norm = d.k_norm = { HEXRT_LLM_BUF_NONE, 0 };

            L.an  = (float *)alloc0(D * 4, d.attn_norm);
            L.asn = (float *)alloc0(QDIM * 4, d.attn_sub_norm);
            L.fn  = (float *)alloc0(D * 4, d.ffn_norm);
            L.fsn = (float *)alloc0(DFF * 4, d.ffn_sub_norm);
            for (uint32_t i = 0; i < D; i++)    { L.an[i]  = rng.next_f32(0.8f, 1.2f); L.fn[i] = rng.next_f32(0.8f, 1.2f); }
            for (uint32_t i = 0; i < QDIM; i++) L.asn[i] = rng.next_f32(0.8f, 1.2f);
            for (uint32_t i = 0; i < DFF; i++)  L.fsn[i] = rng.next_f32(0.8f, 1.2f);

            L.wq = (uint8_t *)alloc0((size_t)QDIM * (D / 4), d.wq);     L.sq = (float *)alloc0(QDIM * 4, d.sq);
            L.wk = (uint8_t *)alloc0((size_t)KVDIM * (D / 4), d.wk);    L.sk = (float *)alloc0(KVDIM * 4, d.sk);
            L.wv = (uint8_t *)alloc0((size_t)KVDIM * (D / 4), d.wv);    L.sv = (float *)alloc0(KVDIM * 4, d.sv);
            L.wo = (uint8_t *)alloc0((size_t)D * (QDIM / 4), d.wo);     L.so = (float *)alloc0(D * 4, d.so);
            L.wg = (uint8_t *)alloc0((size_t)DFF * (D / 4), d.wgate);   L.sg = (float *)alloc0(DFF * 4, d.sgate);
            L.wu = (uint8_t *)alloc0((size_t)DFF * (D / 4), d.wup);     L.su = (float *)alloc0(DFF * 4, d.sup);
            L.wd = (uint8_t *)alloc0((size_t)D * (DFF / 4), d.wdown);   L.sd = (float *)alloc0(D * 4, d.sdown);

            fill_w2(L.wq, (size_t)QDIM * (D / 4));  fill_sc(L.sq, QDIM,  0.04f);
            fill_w2(L.wk, (size_t)KVDIM * (D / 4)); fill_sc(L.sk, KVDIM, 0.04f);
            fill_w2(L.wv, (size_t)KVDIM * (D / 4)); fill_sc(L.sv, KVDIM, 0.04f);
            fill_w2(L.wo, (size_t)D * (QDIM / 4));  fill_sc(L.so, D,     0.04f);
            fill_w2(L.wg, (size_t)DFF * (D / 4));   fill_sc(L.sg, DFF,   0.04f);
            fill_w2(L.wu, (size_t)DFF * (D / 4));   fill_sc(L.su, DFF,   0.04f);
            fill_w2(L.wd, (size_t)D * (DFF / 4));   fill_sc(L.sd, D,     0.04f);

            alloc1((size_t)MAXSEQ * KVDIM * 2, d.k_cache);
            alloc1((size_t)MAXSEQ * KVDIM * 2, d.v_cache);
            L.k_cache.assign((size_t)MAXSEQ * KVDIM, 0.0f);
            L.v_cache.assign((size_t)MAXSEQ * KVDIM, 0.0f);
        }

        hexrt_buf_sync_end(&bank0, HEXRT_SYNC_WRITE);
        hexrt_buf_sync_end(&bank1, HEXRT_SYNC_WRITE);

        /* INIT_MODEL */
        {
            remote_arg pra[2]{};
            pra[0].buf = { &cfg, sizeof(cfg) };
            pra[1].buf = { descs.data(), descs.size() * sizeof(hexrt_llm_layer_desc_t) };
            int rc = h_invoke(h, scalars_make(HEXRT_LLM_METHOD_INIT_MODEL, 2, 0), pra);
            if (rc != 0) { std::fprintf(stderr, "FAIL: INIT_MODEL rc=0x%x\n", rc); return 1; }
        }

        /* Run CPU reference for 6 tokens */
        const int32_t seq_toks[6] = { 17, 299, 42, 405, 88, 511 };
        std::vector<std::vector<float>> cpu_logits(6, std::vector<float>(V));
        auto cpu_step = [&](int32_t tok, uint32_t pos, std::vector<float> &out_l) {
            std::vector<float> x(D), xn(D), q(QDIM), k(KVDIM), v(KVDIM), aout(QDIM), g(DFF), u(DFF), fnm(DFF);
            /* Sharded embd lookup */
            uint32_t s = (uint32_t)tok / (V / 2), row = (uint32_t)tok % (V / 2);
            uint32_t nb = row / 32, lane = row % 32, K4 = D / 4;
            for (uint32_t kg = 0; kg < K4; kg++) {
                const int8_t *q4 = emb_w[s] + (size_t)(nb * K4 + kg) * 128 + lane * 4;
                for (int j = 0; j < 4; j++) x[4 * kg + j] = (float)q4[j] * emb_s[s][row];
            }
            const float *rp = rope_tbl + (size_t)pos * HD;
            for (uint32_t il = 0; il < NL; il++) {
                auto &L = cl[il];
                cpu_rmsnorm(x.data(), L.an, xn.data(), D, cfg.rms_norm_eps);
                cpu_lut_gemv_2b(L.wq, L.sq, xn.data(), q.data(), QDIM, D, false);
                cpu_lut_gemv_2b(L.wk, L.sk, xn.data(), k.data(), KVDIM, D, false);
                cpu_lut_gemv_2b(L.wv, L.sv, xn.data(), v.data(), KVDIM, D, false);
                cpu_rope(q.data(), rp, NH, HD, true);
                cpu_rope(k.data(), rp, NKV, HD, true);
                std::memcpy(L.k_cache.data() + (size_t)pos * KVDIM, k.data(), KVDIM * 4);
                std::memcpy(L.v_cache.data() + (size_t)pos * KVDIM, v.data(), KVDIM * 4);
                cpu_gqa_attn(q.data(), L.k_cache.data(), L.v_cache.data(), aout.data(), NH, NKV, HD, pos + 1);
                cpu_rmsnorm(aout.data(), L.asn, xn.data(), QDIM, cfg.rms_norm_eps);
                cpu_lut_gemv_2b(L.wo, L.so, xn.data(), x.data(), D, QDIM, true);

                cpu_rmsnorm(x.data(), L.fn, xn.data(), D, cfg.rms_norm_eps);
                cpu_lut_gemv_2b(L.wg, L.sg, xn.data(), g.data(), DFF, D, false);
                cpu_lut_gemv_2b(L.wu, L.su, xn.data(), u.data(), DFF, D, false);
                for (uint32_t i = 0; i < DFF; i++) { float r = std::max(0.0f, g[i]); g[i] = r * r * u[i]; }
                cpu_rmsnorm(g.data(), L.fsn, fnm.data(), DFF, cfg.rms_norm_eps);
                cpu_lut_gemv_2b(L.wd, L.sd, fnm.data(), x.data(), D, DFF, true);
            }
            cpu_rmsnorm(x.data(), out_norm, xn.data(), D, cfg.rms_norm_eps);
            cpu_q8_gemv(emb_w[0], emb_s[0], xn.data(), out_l.data(),         V / 2, D);
            cpu_q8_gemv(emb_w[1], emb_s[1], xn.data(), out_l.data() + V / 2, V / 2, D);
        };
        for (uint32_t t = 0; t < 6; t++) cpu_step(seq_toks[t], t, cpu_logits[t]);

        /* DSP: 1-kick 4-token prefill (pos=0..3) + 2 single-token decodes (pos=4, pos=5) */
        hexrt_llm_fwd_req_t req{ 0, 4, 1, 4, 0, 0 };
        hexrt_llm_fwd_stats_t st{};
        remote_arg pra[3]{};
        pra[0].buf = { &req, sizeof(req) };
        pra[1].buf = { (void *)seq_toks, 4 * sizeof(int32_t) };
        pra[2].buf = { &st, sizeof(st) };
        if (h_invoke(h, scalars_make(HEXRT_LLM_METHOD_FORWARD_TOKENS, 2, 1), pra) != 0) {
            std::fprintf(stderr, "FAIL: FORWARD_TOKENS prefill\n"); return 1;
        }
        hexrt_buf_sync_begin(&bank0, HEXRT_SYNC_READ);
        double cos3 = cosine_sim(logits_out, cpu_logits[3].data(), V);
        int cpu_arg3 = (int)(std::max_element(cpu_logits[3].begin(), cpu_logits[3].end()) - cpu_logits[3].begin());
        hexrt_buf_sync_end(&bank0, HEXRT_SYNC_READ);
        std::printf("[8a] 1-Kick 4-Token Prefill (2L BitNet, persistent DMA-BUF): cos=%.6f | argmax dsp=%d cpu=%d | dsp=%llu us [%s]\n",
                    cos3, st.argmax_token, cpu_arg3, (unsigned long long)st.t_total_us,
                    (cos3 > 0.999 && st.argmax_token == cpu_arg3) ? "PASS" : "FAIL");
        if (cos3 <= 0.999 || st.argmax_token != cpu_arg3) return 1;

        for (uint32_t pos = 4; pos < 6; pos++) {
            req = { pos, 1, 1, 4, 0, 0 };
            pra[1].buf = { (void *)&seq_toks[pos], sizeof(int32_t) };
            if (h_invoke(h, scalars_make(HEXRT_LLM_METHOD_FORWARD_TOKENS, 2, 1), pra) != 0) {
                std::fprintf(stderr, "FAIL: FORWARD_TOKENS decode pos=%u\n", pos); return 1;
            }
            hexrt_buf_sync_begin(&bank0, HEXRT_SYNC_READ);
            double c = cosine_sim(logits_out, cpu_logits[pos].data(), V);
            int cpu_arg = (int)(std::max_element(cpu_logits[pos].begin(), cpu_logits[pos].end()) - cpu_logits[pos].begin());
            hexrt_buf_sync_end(&bank0, HEXRT_SYNC_READ);
            std::printf("[8b] 1-Kick Decode pos=%u: cos=%.6f | argmax dsp=%d cpu=%d | total=%llu us (gemv=%llu lut=%llu attn=%llu lm=%llu) [%s]\n",
                        pos, c, st.argmax_token, cpu_arg,
                        (unsigned long long)st.t_total_us, (unsigned long long)st.t_gemv_us,
                        (unsigned long long)st.t_lut_us, (unsigned long long)st.t_attn_us,
                        (unsigned long long)st.t_lmhead_us,
                        (c > 0.999 && st.argmax_token == cpu_arg) ? "PASS" : "FAIL");
            if (c <= 0.999 || st.argmax_token != cpu_arg) return 1;
        }

        (void)hidden_out;

        /* 9. Full 2-layer persistent Q4_0 (W4A8) SwiGLU Transformer (6-tok batched prefill + M=1 decode) */
        {
            hexrt_buf_sync_begin(&bank0, HEXRT_SYNC_WRITE);
            hexrt_buf_sync_begin(&bank1, HEXRT_SYNC_WRITE);
            off0 = 0;
            off1 = 0;

            hexrt_llm_model_cfg_t qcfg{};
            qcfg.vocab_size      = V;
            qcfg.d_model         = D;
            qcfg.n_layers        = NL;
            qcfg.n_heads         = NH;
            qcfg.n_kv_heads      = NKV;
            qcfg.head_dim        = HD;
            qcfg.d_ff            = DFF;
            qcfg.max_seq         = MAXSEQ;
            qcfg.flags           = HEXRT_LLM_FLAG_WEIGHTS_Q4_0 | HEXRT_LLM_FLAG_TIED_EMBD;
            qcfg.n_threads       = 4;
            qcfg.rope_theta      = 500000.0f;
            qcfg.rms_norm_eps    = 1e-5f;
            qcfg.n_embd_shards   = 1;
            qcfg.n_lmhead_shards = 1;
            qcfg.embd_shard_rows[0] = qcfg.lmhead_shard_rows[0] = V;

            int8_t *qemb_w = (int8_t *)alloc0((size_t)V * D, qcfg.tok_embd[0]);
            float  *qemb_s = (float  *)alloc0((size_t)V * 4, qcfg.tok_embd_scales[0]);
            qcfg.lm_head[0]        = qcfg.tok_embd[0];
            qcfg.lm_head_scales[0] = qcfg.tok_embd_scales[0];
            for (size_t i = 0; i < (size_t)V * D; i++) qemb_w[i] = (int8_t)((int)(rng.next_u32() >> 24) - 128);
            for (uint32_t i = 0; i < V; i++) qemb_s[i] = rng.next_f32(0.002f, 0.008f);

            float *qout_norm   = (float *)alloc0(D * 4, qcfg.output_norm);
            float *qlogits_out = (float *)alloc0(V * 4, qcfg.logits_out);
            float *qhidden_out = (float *)alloc0(D * 4, qcfg.hidden_out);
            float *qrope_tbl   = (float *)alloc0((size_t)MAXSEQ * HD * 4, qcfg.rope_cos_sin);
            for (uint32_t i = 0; i < D; i++) qout_norm[i] = rng.next_f32(0.7f, 1.3f);
            build_rope_table(qrope_tbl, MAXSEQ, HD, qcfg.rope_theta);

            struct Q4CpuLayer {
                float *an, *fn;
                uint8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd;
                std::vector<float> k_cache, v_cache;
            };
            std::vector<Q4CpuLayer> qcl(NL);
            std::vector<hexrt_llm_layer_desc_t> qdescs(NL);
            auto fill_q4 = [&](uint32_t N, uint32_t K, hexrt_llm_buf_ref_t &ref) -> uint8_t * {
                const uint32_t n_nb = N / 128, n_kt = K / 32;
                uint8_t *dst = (uint8_t *)alloc0((size_t)n_nb * n_kt * 2560, ref);
                for (uint32_t nb = 0; nb < n_nb; nb++) {
                    for (uint32_t kt = 0; kt < n_kt; kt++) {
                        uint8_t *tile = dst + ((size_t)nb * n_kt + kt) * 2560;
                        for (size_t i = 0; i < 2048; i++) tile[i] = (uint8_t)(rng.next_u32() >> 24);
                        float *sc = reinterpret_cast<float *>(tile + 2048);
                        for (uint32_t r = 0; r < 128; r++) sc[r] = rng.next_f32(0.005f, 0.02f);
                    }
                }
                return dst;
            };

            for (uint32_t il = 0; il < NL; il++) {
                auto &d = qdescs[il];
                auto &L = qcl[il];
                d.attn_sub_norm = d.ffn_sub_norm = { HEXRT_LLM_BUF_NONE, 0 };
                d.sq = d.sk = d.sv = d.so = d.sgate = d.sup = d.sdown = { HEXRT_LLM_BUF_NONE, 0 };
                d.bq = d.bk = d.bv = d.q_norm = d.k_norm = { HEXRT_LLM_BUF_NONE, 0 };

                L.an = (float *)alloc0(D * 4, d.attn_norm);
                L.fn = (float *)alloc0(D * 4, d.ffn_norm);
                for (uint32_t i = 0; i < D; i++) { L.an[i] = rng.next_f32(0.8f, 1.2f); L.fn[i] = rng.next_f32(0.8f, 1.2f); }

                L.wq = fill_q4(QDIM,  D,    d.wq);
                L.wk = fill_q4(KVDIM, D,    d.wk);
                L.wv = fill_q4(KVDIM, D,    d.wv);
                L.wo = fill_q4(D,     QDIM, d.wo);
                L.wg = fill_q4(DFF,   D,    d.wgate);
                L.wu = fill_q4(DFF,   D,    d.wup);
                L.wd = fill_q4(D,     DFF,  d.wdown);

                alloc1((size_t)MAXSEQ * KVDIM * 2, d.k_cache);
                alloc1((size_t)MAXSEQ * KVDIM * 2, d.v_cache);
                L.k_cache.assign((size_t)MAXSEQ * KVDIM, 0.0f);
                L.v_cache.assign((size_t)MAXSEQ * KVDIM, 0.0f);
            }

            hexrt_buf_sync_end(&bank0, HEXRT_SYNC_WRITE);
            hexrt_buf_sync_end(&bank1, HEXRT_SYNC_WRITE);

            {
                remote_arg pra[2]{};
                pra[0].buf = { &qcfg, sizeof(qcfg) };
                pra[1].buf = { qdescs.data(), qdescs.size() * sizeof(hexrt_llm_layer_desc_t) };
                int rc = h_invoke(h, scalars_make(HEXRT_LLM_METHOD_INIT_MODEL, 2, 0), pra);
                if (rc != 0) { std::fprintf(stderr, "FAIL: Q4_0 INIT_MODEL rc=0x%x\n", rc); return 1; }
            }

            const int32_t qseq_toks[12] = { 13, 177, 42, 301, 88, 499, 211, 7, 155, 64, 389, 23 };
            std::vector<std::vector<float>> qcpu_logits(12, std::vector<float>(V));
            auto cpu_q4_step = [&](int32_t tok, uint32_t pos, std::vector<float> &out_l) {
                std::vector<float> x(D), xn(D), q(QDIM), k(KVDIM), v(KVDIM), aout(QDIM), g(DFF), u(DFF);
                uint32_t row = (uint32_t)tok, nb = row / 32, lane = row % 32, K4 = D / 4;
                for (uint32_t kg = 0; kg < K4; kg++) {
                    const int8_t *q4 = qemb_w + (size_t)(nb * K4 + kg) * 128 + lane * 4;
                    for (int j = 0; j < 4; j++) x[4 * kg + j] = (float)q4[j] * qemb_s[row];
                }
                const float *rp = qrope_tbl + (size_t)pos * HD;
                for (uint32_t il = 0; il < NL; il++) {
                    auto &L = qcl[il];
                    cpu_rmsnorm(x.data(), L.an, xn.data(), D, qcfg.rms_norm_eps);
                    cpu_q4_gemv(L.wq, xn.data(), q.data(), QDIM,  D, false);
                    cpu_q4_gemv(L.wk, xn.data(), k.data(), KVDIM, D, false);
                    cpu_q4_gemv(L.wv, xn.data(), v.data(), KVDIM, D, false);
                    cpu_rope(q.data(), rp, NH,  HD, false);
                    cpu_rope(k.data(), rp, NKV, HD, false);
                    std::memcpy(L.k_cache.data() + (size_t)pos * KVDIM, k.data(), KVDIM * 4);
                    std::memcpy(L.v_cache.data() + (size_t)pos * KVDIM, v.data(), KVDIM * 4);
                    cpu_gqa_attn(q.data(), L.k_cache.data(), L.v_cache.data(), aout.data(), NH, NKV, HD, pos + 1);
                    cpu_q4_gemv(L.wo, aout.data(), x.data(), D, QDIM, true);

                    cpu_rmsnorm(x.data(), L.fn, xn.data(), D, qcfg.rms_norm_eps);
                    cpu_q4_gemv(L.wg, xn.data(), g.data(), DFF, D, false);
                    cpu_q4_gemv(L.wu, xn.data(), u.data(), DFF, D, false);
                    for (uint32_t i = 0; i < DFF; i++) {
                        float sg = 1.0f / (1.0f + std::exp(-g[i]));
                        g[i] = g[i] * sg * u[i];
                    }
                    cpu_q4_gemv(L.wd, g.data(), x.data(), D, DFF, true);
                }
                cpu_rmsnorm(x.data(), qout_norm, xn.data(), D, qcfg.rms_norm_eps);
                cpu_q8_gemv(qemb_w, qemb_s, xn.data(), out_l.data(), V, D);
            };
            for (uint32_t t = 0; t < 12; t++) cpu_q4_step(qseq_toks[t], t, qcpu_logits[t]);

            /* [9a] 8-token batched prefill exercises the bare-metal HMX W8A8 Q4_0 systolic path */
            hexrt_llm_fwd_req_t qreq{ 0, 8, 1, 4, 0, 0 };
            hexrt_llm_fwd_stats_t qst{};
            remote_arg qpra[3]{};
            qpra[0].buf = { &qreq, sizeof(qreq) };
            qpra[1].buf = { (void *)qseq_toks, 8 * sizeof(int32_t) };
            qpra[2].buf = { &qst, sizeof(qst) };
            if (h_invoke(h, scalars_make(HEXRT_LLM_METHOD_FORWARD_TOKENS, 2, 1), qpra) != 0) {
                std::fprintf(stderr, "FAIL: Q4_0 HMX FORWARD_TOKENS prefill\n"); return 1;
            }
            hexrt_buf_sync_begin(&bank0, HEXRT_SYNC_READ);
            double cos7 = cosine_sim(qlogits_out, qcpu_logits[7].data(), V);
            int cpu_arg7 = (int)(std::max_element(qcpu_logits[7].begin(), qcpu_logits[7].end()) - qcpu_logits[7].begin());
            hexrt_buf_sync_end(&bank0, HEXRT_SYNC_READ);
            std::printf("[9a] 1-Kick 8-Token Prefill (2L Q4_0 HMX W8A8): cos=%.6f | argmax dsp=%d cpu=%d | dsp=%llu us [%s]\n",
                        cos7, qst.argmax_token, cpu_arg7, (unsigned long long)qst.t_total_us,
                        (cos7 > 0.995 && qst.argmax_token == cpu_arg7) ? "PASS" : "FAIL");
            if (cos7 <= 0.995 || qst.argmax_token != cpu_arg7) return 1;

            /* [9b] 2-token delta prefill exercises the HVX batched Q4_0 fallback path */
            qreq = { 8, 2, 1, 4, 0, 0 };
            qpra[1].buf = { (void *)(qseq_toks + 8), 2 * sizeof(int32_t) };
            if (h_invoke(h, scalars_make(HEXRT_LLM_METHOD_FORWARD_TOKENS, 2, 1), qpra) != 0) {
                std::fprintf(stderr, "FAIL: Q4_0 HVX 2-tok prefill\n"); return 1;
            }
            hexrt_buf_sync_begin(&bank0, HEXRT_SYNC_READ);
            double cos9 = cosine_sim(qlogits_out, qcpu_logits[9].data(), V);
            int cpu_arg9 = (int)(std::max_element(qcpu_logits[9].begin(), qcpu_logits[9].end()) - qcpu_logits[9].begin());
            hexrt_buf_sync_end(&bank0, HEXRT_SYNC_READ);
            std::printf("[9b] 1-Kick 2-Token Prefill (2L Q4_0 HVX batch): cos=%.6f | argmax dsp=%d cpu=%d | dsp=%llu us [%s]\n",
                        cos9, qst.argmax_token, cpu_arg9, (unsigned long long)qst.t_total_us,
                        (cos9 > 0.995 && qst.argmax_token == cpu_arg9) ? "PASS" : "FAIL");
            if (cos9 <= 0.995 || qst.argmax_token != cpu_arg9) return 1;

            /* [9c] M=1 Q4_0 HVX decode tokens */
            for (uint32_t pos = 10; pos < 12; pos++) {
                qreq = { pos, 1, 1, 4, 0, 0 };
                qpra[1].buf = { (void *)&qseq_toks[pos], sizeof(int32_t) };
                if (h_invoke(h, scalars_make(HEXRT_LLM_METHOD_FORWARD_TOKENS, 2, 1), qpra) != 0) {
                    std::fprintf(stderr, "FAIL: Q4_0 FORWARD_TOKENS decode pos=%u\n", pos); return 1;
                }
                hexrt_buf_sync_begin(&bank0, HEXRT_SYNC_READ);
                double c = cosine_sim(qlogits_out, qcpu_logits[pos].data(), V);
                int cpu_arg = (int)(std::max_element(qcpu_logits[pos].begin(), qcpu_logits[pos].end()) - qcpu_logits[pos].begin());
                hexrt_buf_sync_end(&bank0, HEXRT_SYNC_READ);
                std::printf("[9c] 1-Kick Q4_0 Decode pos=%u: cos=%.6f | argmax dsp=%d cpu=%d | total=%llu us (gemv=%llu attn=%llu lm=%llu) [%s]\n",
                            pos, c, qst.argmax_token, cpu_arg,
                            (unsigned long long)qst.t_total_us, (unsigned long long)qst.t_gemv_us,
                            (unsigned long long)qst.t_attn_us, (unsigned long long)qst.t_lmhead_us,
                            (c > 0.995 && qst.argmax_token == cpu_arg) ? "PASS" : "FAIL");
                if (c <= 0.995 || qst.argmax_token != cpu_arg) return 1;
            }
            (void)qhidden_out;
        }

        hexrt_cdsp_close(&sess);
        hexrt_buf_free(&bank1);
        hexrt_buf_free(&bank0);
        dlclose(dl);
    }

    std::printf("===============================================================================\n");
    std::printf("  ALL HEXAGON v73 BARE-METAL LLM KERNELS & 1-KICK TRANSFORMER TESTS PASSED!\n");
    std::printf("===============================================================================\n");
    return 0;
}
