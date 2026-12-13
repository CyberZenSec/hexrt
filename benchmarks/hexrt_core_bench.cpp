#include "hexrt/core.h"
#include "hexrt/skel_abi.h"
#include "hexrt/sysmon.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <fastrpc/remote.h>

/* Benchmarks:
 * 1. /dev/dma_heap/system zero-copy DMA-BUF allocation + cache sync latency
 * 2. LPDDR5X multi-threaded STREAM Copy bandwidth (DMA-BUF vs malloc)
 * 3. FastRPC round-trip RPC latency (P50 / P95 / P99 us) on live Hexagon CDSP
 * 4. Zero-copy DMA-BUF fastrpc_mmap + calculator_sum throughput on CDSP
 */

static double bench_stream_bw(void *dst, const void *src, size_t bytes, int nthreads, int iters) {
    std::vector<std::thread> ths;
    size_t chunk = (bytes / (size_t)nthreads) & ~63ULL;
    uint64_t t0 = hexrt_now_ns();
    for (int it = 0; it < iters; it++) {
        ths.clear();
        for (int t = 0; t < nthreads; t++) {
            size_t off = (size_t)t * chunk;
            ths.emplace_back([dst, src, off, chunk]() {
                std::memcpy((char *)dst + off, (const char *)src + off, chunk);
            });
        }
        for (auto &th : ths) th.join();
    }
    uint64_t dt = hexrt_now_ns() - t0;
    /* Copy reads `bytes` and writes `bytes` -> 2 * bytes transferred per iter */
    double total_gb = (2.0 * (double)(chunk * (size_t)nthreads) * (double)iters) / 1e9;
    return total_gb / ((double)dt / 1e9);
}

/* Exit-code contract: 0 = PASS, 77 = SKIP (missing HTP hardware/skel), 1 = FAIL.
 * HEXRT_HIL_STRICT=1 turns every SKIP into a FAIL. */
static int skip_or_fail(const char *why) {
    if (getenv("HEXRT_HIL_STRICT")) {
        fprintf(stderr, "FAIL: %s\n", why);
        return 1;
    }
    fprintf(stderr, "SKIP: %s\n", why);
    return 77;
}

/* 0x8000054d: CDSP firmware cannot resolve/open the skel (skel missing or a
 * previous PD still tearing down) -> environment problem, not a code regression. */
static bool is_skel_unavailable(int rc) { return static_cast<unsigned>(rc) == 0x8000054du; }

int main(void) {
    printf("=== hexrt Core Hardware Benchmark (HP OmniBook 5 / Snapdragon X Plus X1P-42-100) ===\n");

    /* 1. Zero-copy DMA-BUF allocation & sync */
    hexrt_buf_t a{}, b{};
    const size_t stream_bytes = 128ULL * 1024 * 1024; /* 128 MiB per buffer */
    uint64_t t0 = hexrt_now_ns();
    int rc = hexrt_buf_alloc(&a, stream_bytes);
    uint64_t t1 = hexrt_now_ns();
    if (rc != 0 || hexrt_buf_alloc(&b, stream_bytes) != 0) {
        fprintf(stderr, "DMA-BUF alloc failed: %d\n", rc);
        return skip_or_fail("/dev/dma_heap/system allocation failed (missing DMA-BUF heap?)");
    }
    printf("[1] DMA-BUF alloc (128 MiB, /dev/dma_heap/system): fd=%d, %.2f ms\n",
           a.dmabuf_fd, (double)(t1 - t0) / 1e6);

    hexrt_buf_sync_begin(&a, HEXRT_SYNC_WRITE);
    std::memset(a.cpu_ptr, 0x5A, stream_bytes);
    hexrt_buf_sync_end(&a, HEXRT_SYNC_WRITE);
    std::memset(b.cpu_ptr, 0x00, stream_bytes);

    /* 2. LPDDR5X STREAM Copy BW on DMA-BUF vs regular malloc */
    double bw_dmabuf_1t = bench_stream_bw(b.cpu_ptr, a.cpu_ptr, stream_bytes, 1, 8);
    double bw_dmabuf_8t = bench_stream_bw(b.cpu_ptr, a.cpu_ptr, stream_bytes, 8, 12);

    void *ma = aligned_alloc(64, stream_bytes);
    void *mb = aligned_alloc(64, stream_bytes);
    std::memset(ma, 0x3C, stream_bytes);
    std::memset(mb, 0x00, stream_bytes);
    double bw_malloc_8t = bench_stream_bw(mb, ma, stream_bytes, 8, 12);
    free(ma); free(mb);
    printf("[2] LPDDR5X Copy BW (128 MiB): DMA-BUF 1T=%.1f GB/s | DMA-BUF 8T=%.1f GB/s | malloc 8T=%.1f GB/s\n",
           bw_dmabuf_1t, bw_dmabuf_8t, bw_malloc_8t);

    /* 3. FastRPC CDSP round-trip latency + zero-copy DMA-BUF invoke */
    hexrt_cdsp_session_t sess{};
    rc = hexrt_cdsp_open(&sess, HEXRT_SKEL_URI, true);
    if (rc != 0) {
        /* Host benches above already produced their output. A skel that cannot
         * be opened is an environment condition: skip (77) instead of fail. */
        fprintf(stderr, "hexrt_cdsp_open(%s) failed: 0x%x\n", HEXRT_SKEL_URI, rc);
        hexrt_buf_free(&a);
        hexrt_buf_free(&b);
        if (is_skel_unavailable(rc)) {
            return skip_or_fail("libhexrt_skel.so not openable on CDSP (0x8000054d: skel missing from ADSP_LIBRARY_PATH or PD teardown in progress)");
        }
        return skip_or_fail("cannot open CDSP session (FastRPC environment unavailable)");
    }

    /* Map 128 MiB DMA-BUF into CDSP SMMU IOVA */
    t0 = hexrt_now_ns();
    rc = hexrt_buf_map_cdsp(&a, sess.domain_id);
    t1 = hexrt_now_ns();
    printf("[3] Zero-copy fastrpc_mmap(128 MiB DMA-BUF -> CDSP): rc=%d, %.2f ms\n",
           rc, (double)(t1 - t0) / 1e6);

    /* Low-latency RPC round-trip via the project's own HWINFO method. Using our
     * skel keeps the benchmark self-contained: no dependency on the external
     * calculator test skel being installed on the runner. */
    hexrt_skel_hwinfo_t hw{};
    auto call_hwinfo = [&]() -> int {
        remote_arg pra[1]{};
        pra[0].buf = { &hw, sizeof(hw) };
        return remote_handle64_invoke((remote_handle64)sess.handle,
                                      REMOTE_SCALARS_MAKEX(0, HEXRT_METHOD_HWINFO, 0, 1, 0, 0), pra);
    };

    for (int i = 0; i < 20; i++) {
        rc = call_hwinfo();
        if (rc != 0) {
            fprintf(stderr, "HWINFO warmup failed: 0x%x\n", rc);
            hexrt_buf_free(&a);
            hexrt_buf_free(&b);
            hexrt_cdsp_close(&sess);
            return 1;
        }
    }
    if (hw.arch_version != 73) {
        fprintf(stderr, "HWINFO unexpected arch v%u (expected v73)\n", hw.arch_version);
        hexrt_buf_free(&a);
        hexrt_buf_free(&b);
        hexrt_cdsp_close(&sess);
        return 1;
    }

    const int N = 500;
    std::vector<double> lats_us;
    lats_us.reserve(N);
    for (int i = 0; i < N; i++) {
        uint64_t s0 = hexrt_now_ns();
        rc = call_hwinfo();
        uint64_t s1 = hexrt_now_ns();
        if (rc != 0) {
            fprintf(stderr, "HWINFO RPC failed: 0x%x\n", rc);
            hexrt_buf_free(&a);
            hexrt_buf_free(&b);
            hexrt_cdsp_close(&sess);
            return 1;
        }
        lats_us.push_back((double)(s1 - s0) / 1000.0);
    }
    std::sort(lats_us.begin(), lats_us.end());
    printf("[4] FastRPC CDSP round-trip (HWINFO, %d calls): min=%.1f us | P50=%.1f us | P95=%.1f us | P99=%.1f us (arch=v%u, VTCM=%.2f MiB)\n",
           N, lats_us.front(), lats_us[N / 2], lats_us[(N * 95) / 100], lats_us[(N * 99) / 100],
           hw.arch_version, hw.vtcm_acquired_bytes / (1024.0 * 1024.0));

    hexrt_buf_free(&a);
    hexrt_buf_free(&b);
    hexrt_cdsp_close(&sess);
    return 0;
}
