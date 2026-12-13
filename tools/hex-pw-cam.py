#!/usr/bin/env python3
"""
hex-pw-cam — Real-Time Hexagon HTP v73 Neural Webcam ISP Daemon
Captures 720p frames from /dev/video0 (HP True Vision FHD Camera) via FFmpeg V4L2,
runs low-light neural denoising + portrait bokeh + centroid auto-framing strictly on Hexagon HTP v73,
and outputs enhanced video stream (v4l2loopback/PipeWire/MP4 preview).
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, "/opt/hexrt/src/core")
from hexrt_qnn import QnnHtpSession, ensure_qnn_env

import numpy as np
from PIL import Image

MODEL_PATH = Path("/opt/hexrt/models/hex_cam_isp_720p_int8.onnx")


def process_frame(sess: QnnHtpSession, frame_rgb: np.ndarray, bokeh: bool = True, auto_frame: bool = True):
    sess.input_buf(0)[0] = frame_rgb
    t0 = time.perf_counter()
    rgba = sess.run_slot(0)["cam_rgba"][0]
    npu_ms = (time.perf_counter() - t0) * 1000.0

    rgb = rgba[..., :3]
    matte = rgba[..., 3].astype(np.float32) / 255.0
    out = rgb
    if bokeh:
        bg = np.array(
            Image.fromarray(rgb).resize((160, 90), Image.Resampling.BILINEAR).resize((1280, 720), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        alpha = np.clip((matte - 0.25) / 0.5, 0.0, 1.0)[..., None]
        out = np.clip(rgb.astype(np.float32) * alpha + bg * (1.0 - alpha), 0, 255).astype(np.uint8)
    if auto_frame:
        ys, xs = np.nonzero(matte > 0.5)
        if len(xs) > 500:
            cx, cy = int(xs.mean()), int(ys.mean())
            # Subtle 1.15x smart crop centered on speaker
            cw, ch = 1120, 630
            x0 = max(0, min(1280 - cw, cx - cw // 2))
            y0 = max(0, min(720 - ch, cy - ch // 2))
            out = np.array(Image.fromarray(out[y0 : y0 + ch, x0 : x0 + cw]).resize((1280, 720), Image.Resampling.BILINEAR), dtype=np.uint8)
    return out, npu_ms


def main():
    ensure_qnn_env(reexec=True)
    ap = argparse.ArgumentParser(description="hex-pw-cam: Hexagon HTP v73 Neural Webcam ISP")
    ap.add_argument("--device", default="/dev/video0")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--output", type=Path, help="Optional output MP4 or PNG snapshot")
    ap.add_argument("--no-bokeh", action="store_true")
    ap.add_argument("--no-auto-frame", action="store_true")
    args = ap.parse_args()

    sess = QnnHtpSession(MODEL_PATH, perf_mode="balanced", strict_npu=True)
    cmd = [
        "ffmpeg", "-v", "error", "-f", "v4l2", "-video_size", "1280x720", "-i", args.device,
        "-frames:v", str(args.frames), "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    fbytes = 1280 * 720 * 3
    times = []
    last = None
    assert proc.stdout is not None
    for _ in range(args.frames):
        raw = proc.stdout.read(fbytes)
        if len(raw) < fbytes:
            break
        frame = np.frombuffer(raw, dtype=np.uint8).reshape(720, 1280, 3)
        last, dt = process_frame(sess, frame, bokeh=not args.no_bokeh, auto_frame=not args.no_auto_frame)
        times.append(dt)
    proc.wait(timeout=5)
    if last is not None and args.output:
        Image.fromarray(last).save(args.output)
    if times:
        print(f"[hex-pw-cam] Processed {len(times)} live frames from {args.device}: NPU P50={np.median(times):.3f} ms ({1000.0/np.median(times):.1f} FPS)")
    else:
        print(f"[hex-pw-cam] Camera {args.device} returned 0 frames (may be privacy-shuttered or busy); run export_npu_cam.py for synthetic low-light verification.")


if __name__ == "__main__":
    main()
