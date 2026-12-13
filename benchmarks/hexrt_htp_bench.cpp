#include "hexrt/core.h"
#include "hexrt/pool.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

/* Real hardware benchmark comparing Hexagon HTP v73 (HMX W8A8 / FP16 / HVX / Conv2D)
 * against 8-core Qualcomm Oryon CPU via libggml-hexagon + libggml-cpu. */

static double bench_matmul(ggml_backend_t backend, const char *label,
                           enum ggml_type w_type, int K, int N, int M, int iters) {
    const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    struct ggml_init_params params = { ctx_size, nullptr, true };
    struct ggml_context *ctx = ggml_init(params);

    /* GGML mul_mat(a=[K, N], b=[K, M]) -> [N, M] */
    struct ggml_tensor *a = ggml_new_tensor_2d(ctx, w_type, K, N);
    struct ggml_tensor *b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor *c = ggml_mul_mat(ctx, a, b);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "[%s] alloc failed\n", label);
        ggml_free(ctx);
        return -1.0;
    }

    /* Populate non-zero quantized/float weights & activations */
    std::vector<float> fa((size_t)K * N, 0.01f);
    std::vector<float> fb((size_t)K * M, 0.02f);
    if (w_type == GGML_TYPE_F32) {
        ggml_backend_tensor_set(a, fa.data(), 0, ggml_nbytes(a));
    } else if (w_type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> ha((size_t)K * N);
        ggml_fp32_to_fp16_row(fa.data(), ha.data(), (int64_t)K * N);
        ggml_backend_tensor_set(a, ha.data(), 0, ggml_nbytes(a));
    } else {
        std::vector<uint8_t> qa(ggml_nbytes(a));
        ggml_quantize_chunk(w_type, fa.data(), qa.data(), 0, N, K, nullptr);
        ggml_backend_tensor_set(a, qa.data(), 0, qa.size());
    }
    ggml_backend_tensor_set(b, fb.data(), 0, ggml_nbytes(b));

    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, c);

    /* Warmup */
    for (int i = 0; i < 3; i++) {
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[%s] graph compute failed\n", label);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return -1.0;
        }
    }

    uint64_t t0 = hexrt_now_ns();
    for (int i = 0; i < iters; i++) {
        ggml_backend_graph_compute(backend, gf);
    }
    uint64_t dt = hexrt_now_ns() - t0;

    double ms = (double)dt / (1e6 * (double)iters);
    double flops = 2.0 * (double)M * (double)N * (double)K;
    double tops = (flops / (ms * 1e-3)) / 1e12;
    double weight_gb = (double)ggml_nbytes(a) / 1e9;
    double bw_gbs = weight_gb / (ms * 1e-3);

    printf("  %-34s | %4dx%4dx%-4d | %7.3f ms | %6.2f TOPS | %5.1f GB/s\n",
           label, M, N, K, ms, tops, bw_gbs);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ms;
}

static double bench_conv2d(ggml_backend_t backend, const char *label,
                           int W, int H, int IC, int OC, int iters) {
    const size_t ctx_size = ggml_tensor_overhead() * 16 + ggml_graph_overhead();
    struct ggml_init_params params = { ctx_size, nullptr, true };
    struct ggml_context *ctx = ggml_init(params);

    /* GGML conv_2d_direct: kernel [KW, KH, IC, OC] (F16), data [W, H, IC, N] (F32) */
    struct ggml_tensor *kern = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 3, 3, IC, OC);
    struct ggml_tensor *inp  = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, W, H, IC, 1);
    struct ggml_tensor *out  = ggml_conv_2d_direct(ctx, kern, inp, 1, 1, 1, 1, 1, 1);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) {
        fprintf(stderr, "[%s] alloc failed\n", label);
        ggml_free(ctx);
        return -1.0;
    }

    std::vector<ggml_fp16_t> hk((size_t)3 * 3 * IC * OC, ggml_fp32_to_fp16(0.05f));
    std::vector<float> hi((size_t)W * H * IC, 0.5f);
    ggml_backend_tensor_set(kern, hk.data(), 0, ggml_nbytes(kern));
    ggml_backend_tensor_set(inp,  hi.data(), 0, ggml_nbytes(inp));

    struct ggml_cgraph *gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    for (int i = 0; i < 2; i++) {
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            fprintf(stderr, "[%s] conv2d failed\n", label);
            ggml_backend_buffer_free(buf);
            ggml_free(ctx);
            return -1.0;
        }
    }

    uint64_t t0 = hexrt_now_ns();
    for (int i = 0; i < iters; i++) {
        ggml_backend_graph_compute(backend, gf);
    }
    uint64_t dt = hexrt_now_ns() - t0;
    double ms = (double)dt / (1e6 * (double)iters);
    double flops = 2.0 * 9.0 * (double)W * (double)H * (double)IC * (double)OC;
    double tflops = (flops / (ms * 1e-3)) / 1e12;
    printf("  %-34s | %dx%d %2d->%-2d | %7.3f ms | %6.2f TFLOPS | %6.1f FPS\n",
           label, W, H, IC, OC, ms, tflops, 1000.0 / ms);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return ms;
}

int main(void) {
    printf("=== hexrt Hexagon HTP v73 Hardware Capabilities & Compute Benchmark ===\n");

    /* 1. Direct FastRPC hwinfo probe */
    hexrt_htp_hwinfo_t hw{};
    int rc = hexrt_query_htp_hwinfo(&hw);
    printf("[1] htp_iface::hwinfo (rc=%d, valid=%d): threads=%u | HVX=%u (128B) | HMX=%u | VTCM=%.2f MiB\n",
           rc, hw.valid ? 1 : 0, hw.n_threads, hw.n_hvx, hw.n_hmx,
           (double)hw.vtcm_bytes / (1024.0 * 1024.0));

    /* 2. Test chunked 640 MiB DMA-BUF allocation + mapping (proves >512 MiB works on slot 0!) */
    hexrt_chunked_tensor_t big{};
    rc = hexrt_chunked_alloc(&big, 640ULL * 1024 * 1024, 128ULL * 1024 * 1024);
    printf("[2] Chunked DMA-BUF tensor (640 MiB in %zu x 128 MiB chunks): alloc rc=%d\n",
           big.num_chunks, rc);
    hexrt_chunked_free(&big);

    /* 3. Load ggml-hexagon (HTP0) & ggml-cpu backends */
    setenv("DSPQUEUE_QUEUE_MONITOR", "2", 0);
    setenv("GGML_HEXAGON_ARCH", "v73", 0);
    setenv("GGML_HEXAGON_OPPOLL", "1", 0);
    const char *htp_lib = getenv("GGML_HEXAGON_LIBHTP_DIR");
    if (!htp_lib || !htp_lib[0]) htp_lib = "/usr/lib/dsp/cdsp";
    setenv("GGML_HEXAGON_LIBHTP_DIR", htp_lib, 0);

    ggml_backend_load_all_from_path(htp_lib);
    ggml_backend_dev_t htp_dev = ggml_backend_dev_by_name("HTP0");
    ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    if (!htp_dev) {
        fprintf(stderr, "HTP0 device not found!\n");
        return 1;
    }

    ggml_backend_t htp = ggml_backend_dev_init(htp_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_dev_init(cpu_dev, nullptr);
    ggml_backend_dev_t cpu_d = ggml_backend_get_device(cpu);
    (void)cpu_d;

    printf("\n[3] Dense GEMM & GEMV (Hexagon HTP v73 vs Oryon CPU):\n");
    printf("  %-34s | %-14s | %-10s | %-11s | %-10s\n", "Kernel", "Shape MxNxK", "Latency", "Throughput", "Wt BW");
    printf("  %s\n", std::string(88, '-').c_str());
    bench_matmul(htp, "HTP0 Q8_0 (HMX W8A8 prefill)",  GGML_TYPE_Q8_0, 2048, 2048, 512, 10);
    bench_matmul(cpu, "CPU  Q8_0 (Oryon prefill)",     GGML_TYPE_Q8_0, 2048, 2048, 512, 5);
    bench_matmul(htp, "HTP0 F16  (HMX FP16 prefill)",  GGML_TYPE_F16,  2048, 2048, 512, 10);
    bench_matmul(htp, "HTP0 Q4_0 (HMX/HVX prefill)",   GGML_TYPE_Q4_0, 4096, 4096, 512, 8);
    bench_matmul(htp, "HTP0 Q4_0 (HVX decode M=1)",    GGML_TYPE_Q4_0, 4096, 4096, 1,   30);
    bench_matmul(cpu, "CPU  Q4_0 (Oryon decode M=1)",  GGML_TYPE_Q4_0, 4096, 4096, 1,   30);
    bench_matmul(htp, "HTP0 Q4_0 (HVX spec M=8)",      GGML_TYPE_Q4_0, 4096, 4096, 8,   20);

    printf("\n[4] Vision 3x3 Conv2D (QuickSRNet-style feature layer, HTP0 vs CPU):\n");
    bench_conv2d(htp, "HTP0 Conv2D 3x3 (540p 32->32)", 960, 540, 32, 32, 5);
    bench_conv2d(cpu, "CPU  Conv2D 3x3 (540p 32->32)", 960, 540, 32, 32, 2);

    ggml_backend_free(htp);
    ggml_backend_free(cpu);
    return 0;
}
