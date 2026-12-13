#ifndef HEXRT_GL_POST_H
#define HEXRT_GL_POST_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct hex_gl_post hex_gl_post_t;

typedef struct hex_gl_post_cfg {
    int   in_w;
    int   in_h;
    int   out_w;
    int   out_h;
    float sharpness;    /* [0.0 .. 1.0], e.g. 0.65 */
    float ssaa_spread;  /* 0.0 (1:1), 0.12 (1.33x), 0.20 (1.67x) */
    int   temporal_on;  /* 0 or 1 */
    float split_x;      /* <0 disabled, [0..1] A/B split divider */
} hex_gl_post_cfg_t;

typedef struct hex_gl_post_info {
    char renderer[128];
    char version[128];
    int  dmabuf_import_supported;
} hex_gl_post_info_t;

hex_gl_post_t *hex_gl_post_create(const hex_gl_post_cfg_t *cfg, hex_gl_post_info_t *info_out);
void           hex_gl_post_destroy(hex_gl_post_t *ctx);

/*
 * Zero-copy DMA-BUF input path: imports dmabuf_fd (RGBA8888, stride_bytes) directly into Adreno X1-45
 * via EGL_EXT_image_dma_buf_import, executes SSAA + AMD FidelityFX RCAS + Temporal + IGN Dither,
 * and optionally reads back RGBA8888 into dst_rgba (or pass NULL for pure GPU timing / FBO output).
 */
int hex_gl_post_process_dmabuf(hex_gl_post_t *ctx, int dmabuf_fd, int stride_bytes,
                               uint8_t *dst_rgba, double *gpu_ms_out);

/* Convenience RGB8 upload -> Adreno RCAS+SSAA+Temporal+IGN -> RGB8 readback (for pipe/video mode) */
int hex_gl_post_process_rgb8(hex_gl_post_t *ctx, const uint8_t *src_rgb,
                             uint8_t *dst_rgb, double *gpu_ms_out);

#ifdef __cplusplus
}
#endif

#endif /* HEXRT_GL_POST_H */
