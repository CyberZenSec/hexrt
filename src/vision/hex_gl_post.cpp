/*
 * hex_gl_post.cpp — Headless Adreno X1-45 EGL/GLES 3.1 + GBM Zero-Copy DMA-BUF Post-Processor
 *
 * Imports /dev/dma_heap/system DMA-BUF fds directly as EGLImageKHR (DRM_FORMAT_ABGR8888)
 * with ZERO CPU-to-GPU copies, executing:
 *   - Ratio-Adaptive Anti-Moire SSAA downscale (e.g. 1440p/1800p -> 1920x1200 OLED)
 *   - Anti-Halo AMD FidelityFX RCAS sharpening
 *   - 3x3 AABB Temporal Stabilizer
 *   - Triangular Interleaved Gradient Noise (IGN) Dither (+-0.5/255)
 */

#include "hexrt/gl_post.h"
#include "rcas_dither.hpp"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <GLES2/gl2ext.h>
#include <gbm.h>
#include <drm/drm_fourcc.h>

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <vector>

namespace {

static constexpr const char *kFullscreenVertGlsl = R"GLSL(#version 310 es
layout(location = 0) out vec2 v_uv;
void main() {
    vec2 pos = vec2((gl_VertexID & 1) << 2, (gl_VertexID & 2) << 1) - 1.0;
    v_uv = pos * 0.5 + 0.5;
    gl_Position = vec4(pos, 0.0, 1.0);
}
)GLSL";

GLuint compile_shader(GLenum type, const char *src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, nullptr);
    glCompileShader(s);
    GLint ok = 0;
    glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetShaderInfoLog(s, sizeof(log), nullptr, log);
        std::fprintf(stderr, "[hex_gl_post] shader compile error:\n%s\n", log);
        glDeleteShader(s);
        return 0;
    }
    return s;
}

GLuint link_program(const char *vs_src, const char *fs_src) {
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    if (!vs || !fs) {
        if (vs) glDeleteShader(vs);
        if (fs) glDeleteShader(fs);
        return 0;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    glDeleteShader(vs);
    glDeleteShader(fs);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024];
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        std::fprintf(stderr, "[hex_gl_post] program link error:\n%s\n", log);
        glDeleteProgram(prog);
        return 0;
    }
    return prog;
}

} // namespace

struct hex_gl_post {
    int drm_fd = -1;
    struct gbm_device *gbm = nullptr;
    EGLDisplay dpy = EGL_NO_DISPLAY;
    EGLContext ctx = EGL_NO_CONTEXT;

    PFNEGLCREATEIMAGEKHRPROC   eglCreateImageKHR_fn = nullptr;
    PFNEGLDESTROYIMAGEKHRPROC  eglDestroyImageKHR_fn = nullptr;
    PFNGLEGLIMAGETARGETTEXTURE2DOESPROC glEGLImageTargetTexture2DOES_fn = nullptr;

    hex_gl_post_cfg_t cfg{};
    GLuint prog = 0;
    GLuint vao = 0;
    GLuint fbo_out = 0;
    GLuint tex_out = 0;
    GLuint tex_in = 0;
    GLuint tex_prev = 0;
    GLuint fbo_prev = 0;
    bool   has_prev = false;
    bool   dmabuf_ok = false;

    GLint u_hr_curr = -1;
    GLint u_hr_prev = -1;
    GLint u_hr_texel = -1;
    GLint u_sharpness = -1;
    GLint u_ssaa_spread = -1;
    GLint u_temporal_on = -1;
    GLint u_split_x = -1;

    std::vector<uint8_t> rgba_in_tmp;
    std::vector<uint8_t> rgba_out_tmp;
};

extern "C" {

hex_gl_post_t *hex_gl_post_create(const hex_gl_post_cfg_t *cfg, hex_gl_post_info_t *info_out) {
    if (!cfg || cfg->in_w <= 0 || cfg->in_h <= 0 || cfg->out_w <= 0 || cfg->out_h <= 0) return nullptr;

    auto *p = new hex_gl_post();
    p->cfg = *cfg;

    p->drm_fd = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
    if (p->drm_fd < 0) {
        std::fprintf(stderr, "[hex_gl_post] failed to open /dev/dri/renderD128\n");
        hex_gl_post_destroy(p);
        return nullptr;
    }

    p->gbm = gbm_create_device(p->drm_fd);
    if (!p->gbm) {
        std::fprintf(stderr, "[hex_gl_post] gbm_create_device failed\n");
        hex_gl_post_destroy(p);
        return nullptr;
    }

    auto get_plat_dpy = reinterpret_cast<PFNEGLGETPLATFORMDISPLAYEXTPROC>(
        eglGetProcAddress("eglGetPlatformDisplayEXT"));
    if (get_plat_dpy) {
        p->dpy = get_plat_dpy(EGL_PLATFORM_GBM_KHR, p->gbm, nullptr);
    } else {
        p->dpy = eglGetDisplay(reinterpret_cast<EGLNativeDisplayType>(p->gbm));
    }
    if (p->dpy == EGL_NO_DISPLAY) {
        std::fprintf(stderr, "[hex_gl_post] eglGetDisplay failed\n");
        hex_gl_post_destroy(p);
        return nullptr;
    }

    EGLint maj = 0, min = 0;
    if (!eglInitialize(p->dpy, &maj, &min)) {
        std::fprintf(stderr, "[hex_gl_post] eglInitialize failed\n");
        hex_gl_post_destroy(p);
        return nullptr;
    }
    eglBindAPI(EGL_OPENGL_ES_API);

    const EGLint cfg_attrs[] = {
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8, EGL_ALPHA_SIZE, 8,
        EGL_NONE
    };
    EGLConfig egl_cfg = nullptr;
    EGLint n_cfg = 0;
    eglChooseConfig(p->dpy, cfg_attrs, &egl_cfg, 1, &n_cfg);

    const EGLint ctx_attrs[] = {
        EGL_CONTEXT_MAJOR_VERSION, 3,
        EGL_CONTEXT_MINOR_VERSION, 1,
        EGL_NONE
    };
    p->ctx = eglCreateContext(p->dpy, n_cfg > 0 ? egl_cfg : EGL_NO_CONFIG_KHR, EGL_NO_CONTEXT, ctx_attrs);
    if (p->ctx == EGL_NO_CONTEXT) {
        std::fprintf(stderr, "[hex_gl_post] eglCreateContext(GLES 3.1) failed\n");
        hex_gl_post_destroy(p);
        return nullptr;
    }

    if (!eglMakeCurrent(p->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, p->ctx)) {
        std::fprintf(stderr, "[hex_gl_post] eglMakeCurrent(surfaceless) failed\n");
        hex_gl_post_destroy(p);
        return nullptr;
    }

    const char *egl_exts = eglQueryString(p->dpy, EGL_EXTENSIONS);
    p->eglCreateImageKHR_fn = reinterpret_cast<PFNEGLCREATEIMAGEKHRPROC>(eglGetProcAddress("eglCreateImageKHR"));
    p->eglDestroyImageKHR_fn = reinterpret_cast<PFNEGLDESTROYIMAGEKHRPROC>(eglGetProcAddress("eglDestroyImageKHR"));
    p->glEGLImageTargetTexture2DOES_fn = reinterpret_cast<PFNGLEGLIMAGETARGETTEXTURE2DOESPROC>(
        eglGetProcAddress("glEGLImageTargetTexture2DOES"));
    p->dmabuf_ok = (egl_exts && std::strstr(egl_exts, "EGL_EXT_image_dma_buf_import") != nullptr &&
                    p->eglCreateImageKHR_fn && p->eglDestroyImageKHR_fn && p->glEGLImageTargetTexture2DOES_fn);

    if (info_out) {
        std::memset(info_out, 0, sizeof(*info_out));
        const char *rend = reinterpret_cast<const char *>(glGetString(GL_RENDERER));
        const char *ver  = reinterpret_cast<const char *>(glGetString(GL_VERSION));
        if (rend) std::snprintf(info_out->renderer, sizeof(info_out->renderer), "%s", rend);
        if (ver)  std::snprintf(info_out->version, sizeof(info_out->version), "%s", ver);
        info_out->dmabuf_import_supported = p->dmabuf_ok ? 1 : 0;
    }

    p->prog = link_program(kFullscreenVertGlsl, hexrt::vision::kRcasPresentFragGlsl);
    if (!p->prog) {
        hex_gl_post_destroy(p);
        return nullptr;
    }

    p->u_hr_curr     = glGetUniformLocation(p->prog, "u_hr_curr");
    p->u_hr_prev     = glGetUniformLocation(p->prog, "u_hr_prev");
    p->u_hr_texel    = glGetUniformLocation(p->prog, "u_hr_texel");
    p->u_sharpness   = glGetUniformLocation(p->prog, "u_sharpness");
    p->u_ssaa_spread = glGetUniformLocation(p->prog, "u_ssaa_spread");
    p->u_temporal_on = glGetUniformLocation(p->prog, "u_temporal_on");
    p->u_split_x     = glGetUniformLocation(p->prog, "u_split_x");

    glGenVertexArrays(1, &p->vao);

    auto make_tex = [](int w, int h) -> GLuint {
        GLuint t = 0;
        glGenTextures(1, &t);
        glBindTexture(GL_TEXTURE_2D, t);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        return t;
    };

    p->tex_in   = make_tex(cfg->in_w, cfg->in_h);
    p->tex_out  = make_tex(cfg->out_w, cfg->out_h);
    p->tex_prev = make_tex(cfg->out_w, cfg->out_h);

    glGenFramebuffers(1, &p->fbo_out);
    glBindFramebuffer(GL_FRAMEBUFFER, p->fbo_out);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, p->tex_out, 0);
    if (glCheckFramebufferStatus(GL_FRAMEBUFFER) != GL_FRAMEBUFFER_COMPLETE) {
        std::fprintf(stderr, "[hex_gl_post] FBO incomplete\n");
        hex_gl_post_destroy(p);
        return nullptr;
    }

    glGenFramebuffers(1, &p->fbo_prev);
    glBindFramebuffer(GL_FRAMEBUFFER, p->fbo_prev);
    glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, p->tex_prev, 0);

    glBindFramebuffer(GL_FRAMEBUFFER, 0);
    return p;
}

void hex_gl_post_destroy(hex_gl_post_t *p) {
    if (!p) return;
    if (p->dpy != EGL_NO_DISPLAY && p->ctx != EGL_NO_CONTEXT) {
        eglMakeCurrent(p->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, p->ctx);
        if (p->fbo_out)  glDeleteFramebuffers(1, &p->fbo_out);
        if (p->fbo_prev) glDeleteFramebuffers(1, &p->fbo_prev);
        if (p->tex_out)  glDeleteTextures(1, &p->tex_out);
        if (p->tex_in)   glDeleteTextures(1, &p->tex_in);
        if (p->tex_prev) glDeleteTextures(1, &p->tex_prev);
        if (p->vao)      glDeleteVertexArrays(1, &p->vao);
        if (p->prog)     glDeleteProgram(p->prog);
        eglMakeCurrent(p->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(p->dpy, p->ctx);
    }
    if (p->dpy != EGL_NO_DISPLAY) eglTerminate(p->dpy);
    if (p->gbm) gbm_device_destroy(p->gbm);
    if (p->drm_fd >= 0) close(p->drm_fd);
    delete p;
}

static void render_pass(hex_gl_post_t *p, GLuint src_tex) {
    glBindFramebuffer(GL_FRAMEBUFFER, p->fbo_out);
    glViewport(0, 0, p->cfg.out_w, p->cfg.out_h);
    glUseProgram(p->prog);

    glActiveTexture(GL_TEXTURE0);
    glBindTexture(GL_TEXTURE_2D, src_tex);
    glUniform1i(p->u_hr_curr, 0);

    glActiveTexture(GL_TEXTURE1);
    glBindTexture(GL_TEXTURE_2D, p->tex_prev);
    glUniform1i(p->u_hr_prev, 1);

    glUniform2f(p->u_hr_texel, 1.0f / (float)p->cfg.in_w, 1.0f / (float)p->cfg.in_h);
    glUniform1f(p->u_sharpness, p->cfg.sharpness);
    glUniform1f(p->u_ssaa_spread, p->cfg.ssaa_spread);
    glUniform1i(p->u_temporal_on, (p->cfg.temporal_on && p->has_prev) ? 1 : 0);
    glUniform1f(p->u_split_x, p->cfg.split_x);

    glBindVertexArray(p->vao);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    /* Update temporal history buffer on GPU (fast framebuffer blit) */
    if (p->cfg.temporal_on) {
        glBindFramebuffer(GL_READ_FRAMEBUFFER, p->fbo_out);
        glBindFramebuffer(GL_DRAW_FRAMEBUFFER, p->fbo_prev);
        glBlitFramebuffer(0, 0, p->cfg.out_w, p->cfg.out_h,
                          0, 0, p->cfg.out_w, p->cfg.out_h,
                          GL_COLOR_BUFFER_BIT, GL_NEAREST);
        p->has_prev = true;
    }
}

int hex_gl_post_process_dmabuf(hex_gl_post_t *p, int dmabuf_fd, int stride_bytes,
                               uint8_t *dst_rgba, double *gpu_ms_out) {
    if (!p || !p->dmabuf_ok || dmabuf_fd < 0) return -1;
    eglMakeCurrent(p->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, p->ctx);

    const EGLint img_attrs[] = {
        EGL_WIDTH, p->cfg.in_w,
        EGL_HEIGHT, p->cfg.in_h,
        EGL_LINUX_DRM_FOURCC_EXT, DRM_FORMAT_ABGR8888,
        EGL_DMA_BUF_PLANE0_FD_EXT, dmabuf_fd,
        EGL_DMA_BUF_PLANE0_OFFSET_EXT, 0,
        EGL_DMA_BUF_PLANE0_PITCH_EXT, stride_bytes,
        EGL_NONE
    };
    EGLImageKHR img = p->eglCreateImageKHR_fn(
        p->dpy, EGL_NO_CONTEXT, EGL_LINUX_DMA_BUF_EXT, nullptr, img_attrs);
    if (img == EGL_NO_IMAGE_KHR) {
        return -2;
    }

    GLuint dmabuf_tex = 0;
    glGenTextures(1, &dmabuf_tex);
    glBindTexture(GL_TEXTURE_2D, dmabuf_tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE);
    p->glEGLImageTargetTexture2DOES_fn(GL_TEXTURE_2D, img);

    auto t0 = std::chrono::steady_clock::now();
    render_pass(p, dmabuf_tex);
    glFinish();
    double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (gpu_ms_out) *gpu_ms_out = dt_ms;

    if (dst_rgba) {
        glBindFramebuffer(GL_FRAMEBUFFER, p->fbo_out);
        glReadPixels(0, 0, p->cfg.out_w, p->cfg.out_h, GL_RGBA, GL_UNSIGNED_BYTE, dst_rgba);
    }

    glDeleteTextures(1, &dmabuf_tex);
    p->eglDestroyImageKHR_fn(p->dpy, img);
    return 0;
}

int hex_gl_post_process_rgb8(hex_gl_post_t *p, const uint8_t *src_rgb,
                             uint8_t *dst_rgb, double *gpu_ms_out) {
    if (!p || !src_rgb || !dst_rgb) return -1;
    eglMakeCurrent(p->dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, p->ctx);

    const size_t in_pix = (size_t)p->cfg.in_w * p->cfg.in_h;
    const size_t out_pix = (size_t)p->cfg.out_w * p->cfg.out_h;
    p->rgba_in_tmp.resize(in_pix * 4);
    p->rgba_out_tmp.resize(out_pix * 4);

    uint8_t *ri = p->rgba_in_tmp.data();
    for (size_t i = 0; i < in_pix; i++) {
        ri[4 * i + 0] = src_rgb[3 * i + 0];
        ri[4 * i + 1] = src_rgb[3 * i + 1];
        ri[4 * i + 2] = src_rgb[3 * i + 2];
        ri[4 * i + 3] = 255;
    }

    glBindTexture(GL_TEXTURE_2D, p->tex_in);
    glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, p->cfg.in_w, p->cfg.in_h,
                    GL_RGBA, GL_UNSIGNED_BYTE, ri);

    auto t0 = std::chrono::steady_clock::now();
    render_pass(p, p->tex_in);
    glFinish();
    double dt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (gpu_ms_out) *gpu_ms_out = dt_ms;

    glBindFramebuffer(GL_FRAMEBUFFER, p->fbo_out);
    glReadPixels(0, 0, p->cfg.out_w, p->cfg.out_h, GL_RGBA, GL_UNSIGNED_BYTE, p->rgba_out_tmp.data());

    const uint8_t *ro = p->rgba_out_tmp.data();
    for (size_t i = 0; i < out_pix; i++) {
        dst_rgb[3 * i + 0] = ro[4 * i + 0];
        dst_rgb[3 * i + 1] = ro[4 * i + 1];
        dst_rgb[3 * i + 2] = ro[4 * i + 2];
    }
    return 0;
}

} // extern "C"
