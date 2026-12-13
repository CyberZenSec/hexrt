#ifndef HEXRT_RCAS_DITHER_HPP
#define HEXRT_RCAS_DITHER_HPP

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace hexrt::vision {

/* GLSL ES 3.1 / Vulkan Compute & Fragment Shaders matching npu-play's visual stack:
 *  - Ratio-adaptive Anti-Moire SSAA downscale (e.g. 1440p/1800p -> 1920x1200 OLED)
 *  - True AMD FidelityFX RCAS with highlight & shadow anti-halo clamping
 *  - Optional 3x3 local HR color AABB Temporal Stabilizer
 *  - Triangular Interleaved Gradient Noise (IGN) Dither (+-0.5/255) for OLED darks
 */
static constexpr const char *kRcasPresentFragGlsl = R"GLSL(#version 310 es
precision mediump float;
layout(location = 0) in vec2 v_uv;
layout(location = 0) out vec4 o_color;

uniform sampler2D u_hr_curr;
uniform sampler2D u_hr_prev;
uniform vec2  u_hr_texel;     // 1.0 / hr_size
uniform float u_sharpness;    // [0.0 .. 1.0]
uniform float u_ssaa_spread;  // 0.0 (1:1), 0.12 (1.33x), 0.20 (1.67x anti-moire)
uniform int   u_temporal_on;  // 0 or 1
uniform float u_split_x;      // <0 disabled, [0..1] A/B divider

float ign_tri(vec2 pos) {
    float n1 = fract(52.9829189 * fract(dot(pos, vec2(0.06711056, 0.00583715))));
    float n2 = fract(52.9829189 * fract(dot(pos + vec2(1.0, 1.0), vec2(0.06711056, 0.00583715))));
    return (n1 + n2 - 1.0) * (0.5 / 255.0);
}

vec3 sample_ssaa(vec2 uv) {
    if (u_ssaa_spread <= 0.001) return texture(u_hr_curr, uv).rgb;
    vec2 d = u_hr_texel * u_ssaa_spread;
    vec3 c0 = texture(u_hr_curr, uv + vec2(-d.x, -d.y)).rgb;
    vec3 c1 = texture(u_hr_curr, uv + vec2( d.x, -d.y)).rgb;
    vec3 c2 = texture(u_hr_curr, uv + vec2(-d.x,  d.y)).rgb;
    vec3 c3 = texture(u_hr_curr, uv + vec2( d.x,  d.y)).rgb;
    return 0.25 * (c0 + c1 + c2 + c3);
}

vec3 apply_rcas(vec2 uv, vec3 e) {
    vec3 b = texture(u_hr_curr, uv + vec2(0.0, -u_hr_texel.y)).rgb;
    vec3 d = texture(u_hr_curr, uv + vec2(-u_hr_texel.x, 0.0)).rgb;
    vec3 f = texture(u_hr_curr, uv + vec2( u_hr_texel.x, 0.0)).rgb;
    vec3 h = texture(u_hr_curr, uv + vec2(0.0,  u_hr_texel.y)).rgb;

    float bL = dot(b, vec3(0.299, 0.587, 0.114));
    float dL = dot(d, vec3(0.299, 0.587, 0.114));
    float eL = dot(e, vec3(0.299, 0.587, 0.114));
    float fL = dot(f, vec3(0.299, 0.587, 0.114));
    float hL = dot(h, vec3(0.299, 0.587, 0.114));

    // Anti-halo bright & shadow lobe limit (AMD FidelityFX RCAS)
    float mn4 = min(min(bL, dL), min(fL, hL));
    float mx4 = max(max(bL, dL), max(fL, hL));
    float hitMin = min(mn4, eL) / max(4.0 * mx4, 1e-4);
    float hitMax = (1.0 - max(mx4, eL)) / max(4.0 * mn4 - 4.0, -1e-4);
    float lobe = max(-hitMin, hitMax);
    float sharp = clamp(u_sharpness, 0.0, 1.0) * 0.25;
    float w = clamp(-lobe, -sharp, 0.0);
    // Clamp dark/bright halo overshoot
    vec3 res = (w * (b + d + f + h) + e) / (4.0 * w + 1.0);
    vec3 mnC = min(min(min(b, d), min(f, h)), e);
    vec3 mxC = max(max(max(b, d), max(f, h)), e);
    return clamp(res, mnC, mxC);
}

void main() {
    vec3 c = sample_ssaa(v_uv);
    if (u_split_x >= 0.0 && v_uv.x < u_split_x) {
        o_color = vec4(clamp(c + ign_tri(gl_FragCoord.xy), 0.0, 1.0), 1.0);
        return;
    }
    if (u_sharpness > 0.001) {
        c = apply_rcas(v_uv, c);
    }
    if (u_temporal_on != 0) {
        vec3 prev = texture(u_hr_prev, v_uv).rgb;
        // 3x3 AABB clamp to reject ghosting while stabilizing static foliage/text
        vec3 mn = c, mx = c;
        for (int dy = -1; dy <= 1; ++dy) {
            for (int dx = -1; dx <= 1; ++dx) {
                vec3 s = texture(u_hr_curr, v_uv + vec2(float(dx), float(dy)) * u_hr_texel).rgb;
                mn = min(mn, s);
                mx = max(mx, s);
            }
        }
        vec3 prev_clamped = clamp(prev, mn, mx);
        float diff = length(c - prev_clamped);
        float alpha = smoothstep(0.01, 0.12, diff);
        c = mix(prev_clamped, c, mix(0.25, 1.0, alpha));
    }
    c = clamp(c + ign_tri(gl_FragCoord.xy), 0.0, 1.0);
    o_color = vec4(c, 1.0);
}
)GLSL";

/* Fast ARM64 CPU fallback for RCAS + Triangular IGN Dither on RGB8 buffers (used in headless/pipe mode). */
inline void rcas_dither_rgb8_cpu(const uint8_t *src, uint8_t *dst, int W, int H, float sharpness) {
    if (sharpness <= 0.001f) {
        std::copy(src, src + (size_t)W * H * 3, dst);
        return;
    }
    const float k = std::clamp(sharpness, 0.0f, 1.0f) * 0.22f;
    for (int y = 0; y < H; ++y) {
        const int ym = std::max(0, y - 1);
        const int yp = std::min(H - 1, y + 1);
        for (int x = 0; x < W; ++x) {
            const int xm = std::max(0, x - 1);
            const int xp = std::min(W - 1, x + 1);
            const uint8_t *pe = src + ((size_t)y * W + x) * 3;
            const uint8_t *pb = src + ((size_t)ym * W + x) * 3;
            const uint8_t *ph = src + ((size_t)yp * W + x) * 3;
            const uint8_t *pd = src + ((size_t)y * W + xm) * 3;
            const uint8_t *pf = src + ((size_t)y * W + xp) * 3;
            uint8_t *po = dst + ((size_t)y * W + x) * 3;

            float n1 = std::fmod(52.9829189f * std::fmod(0.06711056f * x + 0.00583715f * y, 1.0f), 1.0f);
            float dither = (n1 - 0.5f);

            for (int c = 0; c < 3; ++c) {
                float e = (float)pe[c];
                float b = (float)pb[c], h = (float)ph[c], d = (float)pd[c], f = (float)pf[c];
                float mn = std::min(std::min(std::min(b, h), std::min(d, f)), e);
                float mx = std::max(std::max(std::max(b, h), std::max(d, f)), e);
                float lap = e - 0.25f * (b + h + d + f);
                float out = std::clamp(e + 4.0f * k * lap, mn, mx) + dither;
                po[c] = (uint8_t)std::clamp(std::lround(out), 0L, 255L);
            }
        }
    }
}

} // namespace hexrt::vision

#endif
