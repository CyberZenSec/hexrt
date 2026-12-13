/*
 * hex_gl_post_bench.cpp — Live Adreno X1-45 Zero-Copy DMA-BUF + RCAS/SSAA/Temporal/IGN Benchmark
 */

#include "hexrt/core.h"
#include "hexrt/gl_post.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

int main() {
    hex_gl_post_cfg_t cfg{};
    cfg.in_w        = 2560; /* 1440p Hexagon SR output */
    cfg.in_h        = 1440;
    cfg.out_w       = 1920; /* Samsung OLED native resolution */
    cfg.out_h       = 1200;
    cfg.sharpness   = 0.65f;
    cfg.ssaa_spread = 0.12f; /* 1.33x anti-moire SSAA */
    cfg.temporal_on = 1;
    cfg.split_x     = -1.0f;

    hex_gl_post_info_t info{};
    hex_gl_post_t *glp = hex_gl_post_create(&cfg, &info);
    if (!glp) {
        std::fprintf(stderr, "ERROR: hex_gl_post_create failed\n");
        return 1;
    }

    std::printf("=========================================================================\n");
    std::printf("  Adreno X1-45 Zero-Copy DMA-BUF RCAS+SSAA+Temporal+IGN GPU Benchmark\n");
    std::printf("=========================================================================\n");
    std::printf("Renderer: %s\n", info.renderer);
    std::printf("Version:  %s\n", info.version);
    std::printf("EGL_EXT_image_dma_buf_import: %s\n", info.dmabuf_import_supported ? "YES" : "NO");

    const size_t stride = (size_t)cfg.in_w * 4;
    const size_t bytes  = stride * (size_t)cfg.in_h;

    hexrt_buf_t dmabuf{};
    if (hexrt_buf_alloc(&dmabuf, bytes) != 0) {
        std::fprintf(stderr, "ERROR: hexrt_buf_alloc(%zu) failed\n", bytes);
        hex_gl_post_destroy(glp);
        return 1;
    }

    /* Fill DMA-BUF with crisp checkerboard + gradient pattern */
    hexrt_buf_sync_begin(&dmabuf, HEXRT_SYNC_WRITE);
    auto *pix = static_cast<uint8_t *>(dmabuf.cpu_ptr);
    for (int y = 0; y < cfg.in_h; y++) {
        for (int x = 0; x < cfg.in_w; x++) {
            size_t i = ((size_t)y * cfg.in_w + x) * 4;
            uint8_t edge = (((x / 16) + (y / 16)) & 1) ? 210 : 45;
            pix[i + 0] = edge;
            pix[i + 1] = static_cast<uint8_t>((x * 255) / cfg.in_w);
            pix[i + 2] = static_cast<uint8_t>((y * 255) / cfg.in_h);
            pix[i + 3] = 255;
        }
    }
    hexrt_buf_sync_end(&dmabuf, HEXRT_SYNC_WRITE);

    /* Warmup */
    double gpu_ms = 0.0;
    std::vector<uint8_t> out_rgba((size_t)cfg.out_w * cfg.out_h * 4, 0);
    int rc = hex_gl_post_process_dmabuf(glp, dmabuf.dmabuf_fd, (int)stride, out_rgba.data(), &gpu_ms);
    if (rc != 0) {
        std::fprintf(stderr, "ERROR: zero-copy DMA-BUF EGL import failed: %d\n", rc);
        hexrt_buf_free(&dmabuf);
        hex_gl_post_destroy(glp);
        return 1;
    }

    /* Verify non-trivial sharpened output pixels */
    uint64_t sum = 0;
    for (size_t i = 0; i < out_rgba.size(); i += 4) sum += out_rgba[i];
    if (sum == 0) {
        std::fprintf(stderr, "ERROR: output frame is all black!\n");
        hexrt_buf_free(&dmabuf);
        hex_gl_post_destroy(glp);
        return 1;
    }

    /* Timed pure zero-copy GPU runs (50 frames) */
    std::vector<double> lats;
    lats.reserve(50);
    for (int i = 0; i < 50; i++) {
        double dt = 0.0;
        rc = hex_gl_post_process_dmabuf(glp, dmabuf.dmabuf_fd, (int)stride, nullptr, &dt);
        if (rc != 0) return 1;
        lats.push_back(dt);
    }
    std::sort(lats.begin(), lats.end());
    std::printf("[Zero-Copy DMA-BUF 1440p -> 1920x1200 OLED (SSAA+RCAS+Temporal+IGN)]:\n");
    std::printf("  min=%.3f ms | P50=%.3f ms (%.1f FPS) | P95=%.3f ms | P99=%.3f ms | mean_R=%.1f [PASS]\n",
                lats.front(), lats[25], 1000.0 / lats[25], lats[47], lats[49],
                (double)sum / ((double)cfg.out_w * cfg.out_h));

    hexrt_buf_free(&dmabuf);
    hex_gl_post_destroy(glp);
    return 0;
}
