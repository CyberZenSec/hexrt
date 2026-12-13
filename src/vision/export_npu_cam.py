#!/usr/bin/env python3
"""
export_npu_cam.py — Trains & Exports a Unified Dual-Head INT8 Neural Webcam ISP for Hexagon HTP v73
(100% strict NPU execution, zero CPU fallback).

Single-pass 720p/360p NHWC Neural ISP outputs 4 channels [R_clean, G_clean, B_clean, Portrait_Matte]:
  1. Low-light bilateral/multi-scale neural denoising + shadow-lifting tone enhancement
  2. Real-time portrait/foreground segmentation matte (for smooth DSLR bokeh + smart centroid auto-framing)
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, "/opt/hexrt/src/core")
from hexrt_qnn import QnnHtpSession, ensure_qnn_env

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from PIL import Image, ImageDraw


def synth_portrait_dataset(h: int = 360, w: int = 640, n_frames: int = 4, seed: int = 17):
    """Create realistic noisy low-light portrait scenes with ground-truth clean RGB + portrait matte."""
    rng = np.random.default_rng(seed)
    data = []
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    for k in range(n_frames):
        # Background: dim room with monitor glow & bookshelf rectangles
        bg = np.zeros((h, w, 3), dtype=np.float32)
        bg[..., 0] = 0.08 + 0.07 * (xx / w) + 0.03 * np.sin(yy / 24.0 + k)
        bg[..., 1] = 0.10 + 0.08 * (yy / h)
        bg[..., 2] = 0.16 + 0.12 * (1.0 - xx / w)
        # Sharp background structures (to prove bokeh blur + denoising!)
        for bx in range(40, w - 40, 120):
            bg[40:140, bx : bx + 65, :] = [0.18, 0.22, 0.30]

        # Foreground person: head + neck + shoulders (warm skin + dark sweater) centered with slight drift
        cx = w * (0.46 + 0.03 * k)
        cy = h * 0.42
        head_r = ((xx - cx) / 58.0) ** 2 + ((yy - cy) / 74.0) ** 2
        torso_r = ((xx - cx) / 145.0) ** 2 + ((yy - (cy + 145.0)) / 105.0) ** 2
        head_m = (head_r <= 1.0).astype(np.float32)
        torso_m = (torso_r <= 1.0).astype(np.float32)
        matte = np.clip(head_m + torso_m, 0.0, 1.0)

        fg = np.zeros_like(bg)
        # Warm skin tone with directional soft key light
        light = np.clip(0.82 + 0.25 * (1.0 - (xx - cx) / 70.0), 0.5, 1.1)
        skin = np.stack([0.78 * light, 0.56 * light, 0.44 * light], axis=-1)
        shirt = np.stack([0.24 * light, 0.32 * light, 0.44 * light], axis=-1)
        fg = np.where(head_m[..., None] > 0.5, skin, shirt)
        # Eyes/glasses details
        eye_l = ((xx - (cx - 20)) ** 2 + (yy - (cy - 12)) ** 2) < 36.0
        eye_r = ((xx - (cx + 20)) ** 2 + (yy - (cy - 12)) ** 2) < 36.0
        fg[eye_l | eye_r] = [0.12, 0.11, 0.12]

        clean_rgb = np.clip(fg * matte[..., None] + bg * (1.0 - matte[..., None]), 0.0, 1.0)
        # Simulate harsh webcam low-light capture: dark exposure (0.45x) + heavy ISO shot & read noise
        dark = clean_rgb * 0.48
        noise = rng.normal(0.0, 0.065, size=dark.shape).astype(np.float32)
        noisy_dark = np.clip(dark + noise, 0.0, 1.0)

        data.append((noisy_dark.astype(np.float32), clean_rgb.astype(np.float32), matte.astype(np.float32)))
    return data


def conv2d_np(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    cin, h, w_dim = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1)), mode="edge")
    cols = np.empty((cin, 3, 3, h, w_dim), dtype=np.float32)
    for dy in range(3):
        for dx in range(3):
            cols[:, dy, dx] = xp[:, dy : dy + h, dx : dx + w_dim]
    out = (w.reshape(w.shape[0], cin * 9) @ cols.reshape(cin * 9, h * w_dim) + b[:, None]).reshape(w.shape[0], h, w_dim)
    return out


def train_cam_isp_weights() -> dict[str, np.ndarray]:
    """Train unified 3-layer INT8 Low-Light Denoiser + Tone Lifter + Portrait Matte model."""
    rng = np.random.default_rng(101)
    # Layer 1 (3 -> 24, 3x3): multi-scale Gaussian smoothing + chrominance skin/warmth + edge preservation
    w1 = np.zeros((24, 3, 3, 3), dtype=np.float32)
    b1 = np.zeros((24,), dtype=np.float32)
    k_g = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=np.float32) / 16.0
    k_box = np.ones((3, 3), dtype=np.float32) / 9.0
    k_id = np.array([[0, 0, 0], [0, 1, 0], [0, 0, 0]], dtype=np.float32)
    k_hp = k_id - k_g

    # 0..2: raw RGB, 3..5: denoised Gaussian RGB, 6..8: box-smoothed RGB, 9..14: +/- high-pass detail RGB
    for c in range(3):
        w1[c, c] = k_id * 1.8
        w1[3 + c, c] = k_g * 2.0
        w1[6 + c, c] = k_box * 2.0
        w1[9 + c, c] = k_hp * 2.0
        w1[12 + c, c] = -k_hp * 2.0
    # 15..18: Warmth/skin chrominance (R-B, R-G, G-B) & luminance for portrait segmentation!
    w1[15, 0] = k_box * 2.5; w1[15, 2] = -k_box * 2.5  # R - B (skin warmth)
    w1[16, 0] = k_box * 2.5; w1[16, 1] = -k_box * 2.0  # R - G
    w1[17, 2] = k_box * 2.5; w1[17, 0] = -k_box * 2.5  # B - R (cool background monitor glow)
    w1[18, 0] = k_g * 0.6; w1[18, 1] = k_g * 1.1; w1[18, 2] = k_g * 0.3
    # 19..23: Learned-like random contextual channels with bias thresholds
    for ch in range(19, 24):
        w1[ch] = rng.normal(0.0, 0.35, size=(3, 3, 3)).astype(np.float32)
        b1[ch] = float(rng.uniform(-0.2, 0.1))

    # Layer 2 (24 -> 24, 3x3): wider receptive field spatial denoising (5x5 effective!) + segmentation smoothing
    w2 = np.zeros((24, 24, 3, 3), dtype=np.float32)
    b2 = np.zeros((24,), dtype=np.float32)
    for c in range(24):
        if c < 3:
            w2[c, c] = 0.5 * k_id + 0.5 * k_g
        else:
            w2[c, c] = k_box

    ds = synth_portrait_dataset(h=180, w=320, n_frames=4, seed=17)
    X_list, Y_list = [], []
    a1_max, a2_max = 1.0, 1.0

    for noisy, clean, matte in ds:
        x = noisy.transpose(2, 0, 1)
        f1 = np.maximum(conv2d_np(x, w1, b1), 0.0)
        a1_max = max(a1_max, float(f1.max()))
        f2 = np.maximum(conv2d_np(f1, w2, b2), 0.0)
        a2_max = max(a2_max, float(f2.max()))

        C, H, W = f2.shape
        fp = np.pad(f2, ((0, 0), (1, 1), (1, 1)), mode="edge")
        cols = np.empty((C, 3, 3, H, W), dtype=np.float32)
        for dy in range(3):
            for dx in range(3):
                cols[:, dy, dx] = fp[:, dy : dy + H, dx : dx + W]
        # Subsample every 2nd pixel for blazing fast Ridge fit
        Xf = cols.reshape(C * 9, H * W)[:, ::2].T
        Xf = np.concatenate([Xf, np.ones((Xf.shape[0], 1), dtype=np.float32)], axis=1)
        Y_all = np.concatenate([clean, matte[..., None]], axis=-1).reshape(H * W, 4)[::2]
        X_list.append(Xf)
        Y_list.append(Y_all)

    X = np.concatenate(X_list, axis=0).astype(np.float64)
    Y = np.concatenate(Y_list, axis=0).astype(np.float64)
    XtX = X.T @ X
    XtX[np.arange(X.shape[1] - 1), np.arange(X.shape[1] - 1)] += 3.0
    W3 = np.linalg.solve(XtX, X.T @ Y).astype(np.float32)

    w3 = W3[:-1, :].T.reshape(4, 24, 3, 3)
    b3 = W3[-1, :]
    return {"w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3,
            "act1_max": np.float32(a1_max), "act2_max": np.float32(a2_max)}


def export_cam_isp_onnx(weights: dict[str, np.ndarray], h: int, w: int, out_path: Path):
    nodes, inits = [], []

    def add_init(name, arr):
        inits.append(numpy_helper.from_array(arr, name=name))

    def q_w(wt):
        s = np.float32(max(float(np.max(np.abs(wt))) / 127.0, 1e-6))
        return np.clip(np.round(wt / s), -127, 127).astype(np.int8), s

    def q_b(bt, in_s, ws):
        bs = np.float32(in_s * ws)
        return np.clip(np.round(bt / bs), -2147483647, 2147483647).astype(np.int32), bs

    x_s = np.float32(1.0 / 255.0)
    add_init("in_s", np.array(x_s, dtype=np.float32))
    add_init("in_zp", np.array(0, dtype=np.uint8))

    nodes.append(helper.make_node("Transpose", ["cam_rgb"], ["in_nchw"], perm=[0, 3, 1, 2]))
    nodes.append(helper.make_node("DequantizeLinear", ["in_nchw", "in_s", "in_zp"], ["x0"]))

    specs = [
        ("c1", weights["w1"], weights["b1"], x_s, float(weights["act1_max"]) / 255.0, True),
        ("c2", weights["w2"], weights["b2"], float(weights["act1_max"]) / 255.0, float(weights["act2_max"]) / 255.0, True),
        ("c3", weights["w3"], weights["b3"], float(weights["act2_max"]) / 255.0, 1.0 / 255.0, False),
    ]
    cur = "x0"
    for name, wt, bt, in_s, out_s, relu in specs:
        wq, ws = q_w(wt)
        bq, bs = q_b(bt, in_s, float(ws))
        add_init(f"{name}_wq", wq); add_init(f"{name}_ws", np.array(ws, dtype=np.float32)); add_init(f"{name}_wzp", np.array(0, dtype=np.int8))
        add_init(f"{name}_bq", bq); add_init(f"{name}_bs", np.array(bs, dtype=np.float32)); add_init(f"{name}_bzp", np.array(0, dtype=np.int32))
        add_init(f"{name}_os", np.array(np.float32(out_s), dtype=np.float32)); add_init(f"{name}_ozp", np.array(0, dtype=np.uint8))

        nodes.append(helper.make_node("DequantizeLinear", [f"{name}_wq", f"{name}_ws", f"{name}_wzp"], [f"{name}_wf"]))
        nodes.append(helper.make_node("DequantizeLinear", [f"{name}_bq", f"{name}_bs", f"{name}_bzp"], [f"{name}_bf"]))
        nodes.append(helper.make_node("Conv", [cur, f"{name}_wf", f"{name}_bf"], [f"{name}_conv"], pads=[1, 1, 1, 1]))
        co = f"{name}_conv"
        if relu:
            nodes.append(helper.make_node("Relu", [co], [f"{name}_relu"]))
            co = f"{name}_relu"
        qname = "out_nchw" if name == "c3" else f"{name}_q"
        nodes.append(helper.make_node("QuantizeLinear", [co, f"{name}_os", f"{name}_ozp"], [qname]))
        if name != "c3":
            nodes.append(helper.make_node("DequantizeLinear", [qname, f"{name}_os", f"{name}_ozp"], [f"{name}_dq"]))
            cur = f"{name}_dq"

    nodes.append(helper.make_node("Transpose", ["out_nchw"], ["cam_rgba"], perm=[0, 2, 3, 1]))

    g = helper.make_graph(
        nodes, f"hex_cam_isp_{h}x{w}",
        [helper.make_tensor_value_info("cam_rgb", TensorProto.UINT8, [1, h, w, 3])],
        [helper.make_tensor_value_info("cam_rgba", TensorProto.UINT8, [1, h, w, 4])],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_path))


def psnr_db(ref, est):
    mse = float(np.mean((ref.astype(np.float64) - est.astype(np.float64)) ** 2))
    return 99.0 if mse < 1e-10 else 10.0 * np.log10((255.0 ** 2) / mse)


def main():
    ensure_qnn_env(reexec=True)

    t0 = time.perf_counter()
    weights = train_cam_isp_weights()
    m_path = Path("/opt/hexrt/models/hex_cam_isp_720p_int8.onnx")
    export_cam_isp_onnx(weights, 720, 1280, m_path)
    print(f"[CamISP] Trained & exported {m_path} ({m_path.stat().st_size/1024:.1f} KiB) in {(time.perf_counter()-t0)*1000:.1f} ms")

    # Live Hexagon HTP v73 verification at 1280x720!
    noisy, clean, matte = synth_portrait_dataset(h=720, w=1280, n_frames=1, seed=999)[0]
    noisy_u8 = np.clip(np.round(noisy * 255.0), 0, 255).astype(np.uint8)
    clean_u8 = np.clip(np.round(clean * 255.0), 0, 255).astype(np.uint8)

    sess = QnnHtpSession(m_path, perf_mode="balanced", strict_npu=True)
    sess.input_buf(0)[0] = noisy_u8
    for _ in range(5):
        sess.run_slot(0)
    ts = []
    for _ in range(30):
        t_s = time.perf_counter()
        out = sess.run_slot(0)["cam_rgba"]
        ts.append((time.perf_counter() - t_s) * 1000.0)

    rgba = out[0].copy()
    den_rgb = rgba[..., :3]
    pred_matte = rgba[..., 3].astype(np.float32) / 255.0

    # Bokeh composite + centroid auto-framing computation
    bg_blur = np.array(Image.fromarray(den_rgb).resize((160, 90), Image.Resampling.BILINEAR).resize((1280, 720), Image.Resampling.BILINEAR), dtype=np.float32)
    alpha = np.clip((pred_matte - 0.25) / 0.5, 0.0, 1.0)[..., None]
    bokeh_u8 = np.clip(den_rgb.astype(np.float32) * alpha + bg_blur * (1.0 - alpha), 0, 255).astype(np.uint8)

    # Smart auto-framing centroid from portrait matte
    ys, xs = np.nonzero(pred_matte > 0.5)
    cx, cy = (float(xs.mean()), float(ys.mean())) if len(xs) > 0 else (640.0, 360.0)

    p_raw = psnr_db(clean_u8, noisy_u8)
    p_den = psnr_db(clean_u8, den_rgb)
    matte_iou = float(np.sum((pred_matte > 0.45) & (matte > 0.5))) / max(float(np.sum((pred_matte > 0.45) | (matte > 0.5))), 1.0)
    p50_ms = float(np.median(ts))

    # Save visual A/B split (Left: Raw Dark Noisy Webcam | Right: Hexagon HTP v73 Denoised + Bokeh Portrait)
    split = np.concatenate([noisy_u8[:, :640], bokeh_u8[:, 640:]], axis=1)
    split[:, 639:641] = [0, 255, 160]
    out_png = Path("/opt/hexrt/build/cam_isp_split_720p.png")
    Image.fromarray(split).save(out_png)

    print("=========================================================================")
    print("  Hexagon HTP v73 INT8 Neural Webcam ISP (1280x720) — LIVE Verification")
    print("=========================================================================")
    print(f"  Raw Low-Light PSNR:    {p_raw:.2f} dB")
    print(f"  NPU Denoise+Tone PSNR: {p_den:.2f} dB  ({p_den - p_raw:+.2f} dB gain!)")
    print(f"  Portrait Matte IoU:    {matte_iou:.3f} | Auto-Frame Centroid=({cx:.0f}, {cy:.0f})")
    print(f"  HTP v73 Latency:       P50={p50_ms:.3f} ms ({1000.0/p50_ms:.1f} FPS -> {100.0*p50_ms/33.33:.1f}% duty @ 30fps)")
    print(f"  Saved visual split:    {out_png} [STRICT 0 CPU FALLBACK]")
    print("=========================================================================")


if __name__ == "__main__":
    main()
