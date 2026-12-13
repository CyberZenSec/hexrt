#!/usr/bin/env python3
"""
hex-vsr — Real-Time 3-Engine Linux Video Super-Resolution & Stream Upscaler
Snapdragon X Plus (X1P-42-100):
  Stage 1 (Decode):  FFmpeg / Qualcomm Iris V4L2 M2M (h264_v4l2m2m with auto fallback)
  Stage 2 (NPU SR):  Qualcomm Hexagon HTP v73 (QNN EP INT8 QuickSR-Sharp 2x, 0 CPU fallback)
  Stage 3 (GPU Post):Adreno X1-45 EGL/GLES 3.1 (libhex_gl_post.so: SSAA + Anti-Halo RCAS + Temporal + IGN Dither)

All 3 stages run overlapped in a 3-slot AsyncNpuRing pipeline.
"""
from __future__ import annotations

import argparse
import ctypes
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

sys.path.insert(0, "/opt/hexrt/src/core")
from hexrt_qnn import AsyncNpuRing, QnnHtpSession, ensure_qnn_env

import numpy as np


class HexGlPostCfg(ctypes.Structure):
    _fields_ = [
        ("in_w", ctypes.c_int),
        ("in_h", ctypes.c_int),
        ("out_w", ctypes.c_int),
        ("out_h", ctypes.c_int),
        ("sharpness", ctypes.c_float),
        ("ssaa_spread", ctypes.c_float),
        ("temporal_on", ctypes.c_int),
        ("split_x", ctypes.c_float),
    ]


class HexGlPostInfo(ctypes.Structure):
    _fields_ = [
        ("renderer", ctypes.c_char * 128),
        ("version", ctypes.c_char * 128),
        ("dmabuf_import_supported", ctypes.c_int),
    ]


class AdrenoPostProcessor:
    def __init__(self, in_w: int, in_h: int, out_w: int, out_h: int,
                 sharpness: float = 0.65, temporal: bool = True, split_x: float = -1.0):
        self.lib = ctypes.CDLL("/opt/hexrt/build/libhex_gl_post.so")
        self.lib.hex_gl_post_create.argtypes = [ctypes.POINTER(HexGlPostCfg), ctypes.POINTER(HexGlPostInfo)]
        self.lib.hex_gl_post_create.restype = ctypes.c_void_p
        self.lib.hex_gl_post_destroy.argtypes = [ctypes.c_void_p]
        self.lib.hex_gl_post_process_rgb8.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)
        ]
        self.lib.hex_gl_post_process_rgb8.restype = ctypes.c_int

        ratio = max(in_w / out_w, in_h / out_h)
        ssaa_spread = 0.20 if ratio >= 1.5 else (0.12 if ratio > 1.15 else 0.0)
        cfg = HexGlPostCfg(in_w, in_h, out_w, out_h, sharpness, ssaa_spread, 1 if temporal else 0, split_x)
        self.info = HexGlPostInfo()
        self.ctx = self.lib.hex_gl_post_create(ctypes.byref(cfg), ctypes.byref(self.info))
        if not self.ctx:
            raise RuntimeError("Failed to initialize Adreno EGL/GLES 3.1 post-processor")
        self.out_buf = np.empty((out_h, out_w, 3), dtype=np.uint8)

    def process(self, src_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        gpu_ms = ctypes.c_double(0.0)
        rc = self.lib.hex_gl_post_process_rgb8(
            self.ctx, src_rgb.ctypes.data, self.out_buf.ctypes.data, ctypes.byref(gpu_ms)
        )
        if rc != 0:
            raise RuntimeError(f"hex_gl_post_process_rgb8 failed: {rc}")
        return self.out_buf, gpu_ms.value

    def close(self):
        if self.ctx:
            self.lib.hex_gl_post_destroy(self.ctx)
            self.ctx = None


def probe_iris_v4l2_decode(sample_mp4: Path) -> bool:
    """Check if Qualcomm Iris h264_v4l2m2m hardware decode succeeds on this input."""
    res = subprocess.run(
        ["ffmpeg", "-v", "error", "-c:v", "h264_v4l2m2m", "-i", str(sample_mp4),
         "-frames:v", "2", "-f", "null", "-"],
        capture_output=True, text=True, timeout=10
    )
    return res.returncode == 0


def generate_demo_clip(path: Path, width: int, height: int, frames: int = 90, fps: int = 60):
    """Create a crisp moving H.264 test clip (testsrc2 + fine grid + scrolling timestamp)."""
    cmd = [
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", f"testsrc2=size={width}x{height}:rate={fps}:duration={frames/fps:.3f}",
        "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
        str(path),
    ]
    subprocess.run(cmd, check=True)


def run_vsr_pipeline(
    input_path: Path,
    output_path: Path | None,
    res_mode: str = "540p",
    out_w: int = 1920,
    out_h: int = 1080,
    sharpness: float = 0.65,
    temporal: bool = True,
    split_x: float = -1.0,
    use_gpu_post: bool = True,
    max_frames: int = 0,
    raw_stdout: bool = False,
):
    if res_mode == "720p":
        in_w, in_h = 1280, 720
        model_path = Path("/opt/hexrt/models/quicksr_sharp_2x_720p_int8.onnx")
    else:
        in_w, in_h = 960, 540
        model_path = Path("/opt/hexrt/models/quicksr_sharp_2x_540p_int8.onnx")

    sr_w, sr_h = in_w * 2, in_h * 2
    if not model_path.exists():
        raise FileNotFoundError(f"Missing calibrated INT8 SR model: {model_path}. Run export_quicksr_sharp.py first.")

    # Initialize Hexagon HTP v73 NPU session (strict zero CPU fallback!)
    sess = QnnHtpSession(model_path, perf_mode="burst", strict_npu=True, slots=3)
    ring = AsyncNpuRing(sess)

    # Initialize Adreno X1-45 EGL/GLES3 post-processor (optional if user disables GPU post)
    gpu_post = AdrenoPostProcessor(sr_w, sr_h, out_w, out_h, sharpness, temporal, split_x) if use_gpu_post else None

    use_hw_dec = probe_iris_v4l2_decode(input_path) if input_path.exists() else False
    dec_cmd = ["ffmpeg", "-v", "error"]
    if use_hw_dec:
        dec_cmd += ["-c:v", "h264_v4l2m2m"]
    dec_cmd += [
        "-i", str(input_path),
        "-vf", f"scale={in_w}:{in_h}:flags=area",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "-"
    ]
    dec_proc = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, bufsize=in_w * in_h * 3 * 2)

    enc_proc = None
    if output_path is not None:
        enc_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{out_w}x{out_h}", "-r", "60",
            "-i", "-",
            "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18", "-pix_fmt", "yuv420p",
            str(output_path),
        ]
        enc_proc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, bufsize=out_w * out_h * 3 * 2)

    frame_bytes = in_w * in_h * 3
    npu_times: list[float] = []
    gpu_times: list[float] = []
    submitted = 0
    completed = 0

    def decoder_thread():
        nonlocal submitted
        assert dec_proc.stdout is not None
        while True:
            if max_frames > 0 and submitted >= max_frames:
                break
            raw = dec_proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            slot, buf = ring.acquire_input_slot()
            np.copyto(buf[0], np.frombuffer(raw, dtype=np.uint8).reshape(in_h, in_w, 3))
            ring.submit(slot)
            submitted += 1
        ring.submit(None)  # signal EOF to NPU worker

    t_wall0 = time.perf_counter()
    dt_th = threading.Thread(target=decoder_thread, name="hex-vsr-decode", daemon=True)
    dt_th.start()

    while True:
        res = ring.get_output()
        if res is None:
            break
        slot, out_arr, npu_ms = res
        npu_times.append(npu_ms)
        sr_frame = out_arr[0]

        if gpu_post is not None:
            final_frame, gms = gpu_post.process(sr_frame)
            gpu_times.append(gms)
        else:
            final_frame = sr_frame

        if raw_stdout:
            sys.stdout.buffer.write(final_frame.tobytes())
        elif enc_proc is not None and enc_proc.stdin is not None:
            enc_proc.stdin.write(final_frame.tobytes())

        ring.release(slot)
        completed += 1

    dt_th.join(timeout=5.0)
    wall_s = time.perf_counter() - t_wall0

    dec_proc.wait(timeout=5.0)
    if enc_proc is not None:
        if enc_proc.stdin:
            enc_proc.stdin.close()
        enc_proc.wait(timeout=15.0)
    ring.close()
    if gpu_post is not None:
        rend = gpu_post.info.renderer.decode(errors="ignore")
        gpu_post.close()
    else:
        rend = "disabled"

    fps_eff = completed / max(wall_s, 1e-6)
    p50_npu = float(np.median(npu_times)) if npu_times else 0.0
    p50_gpu = float(np.median(gpu_times)) if gpu_times else 0.0
    log = sys.stderr if raw_stdout else sys.stdout
    print("=========================================================================", file=log)
    print(f"  hex-vsr End-to-End 3-Engine Pipeline Complete ({completed} frames)", file=log)
    print("=========================================================================", file=log)
    print(f"  Decode engine:   {'Qualcomm Iris h264_v4l2m2m HW' if use_hw_dec else 'FFmpeg h264 (CPU)'}", file=log)
    print(f"  NPU SR engine:   Hexagon HTP v73 INT8 QuickSR-Sharp ({in_w}x{in_h} -> {sr_w}x{sr_h})", file=log)
    print(f"                   ctx_cache={'HIT' if sess.used_ctx_cache else 'BUILD'} ({sess.load_ms:.1f} ms) | NPU P50={p50_npu:.3f} ms ({1000.0/max(p50_npu,1e-3):.1f} FPS ceiling)", file=log)
    print(f"  GPU Post engine: {rend} ({sr_w}x{sr_h} -> {out_w}x{out_h}, SSAA+RCAS+Temporal+IGN)", file=log)
    print(f"                   Adreno GPU shader P50={p50_gpu:.3f} ms", file=log)
    print(f"  Overlapped Wall: {wall_s:.3f} s total -> {fps_eff:.1f} FPS end-to-end!", file=log)
    if output_path is not None:
        print(f"  Output video:    {output_path} ({output_path.stat().st_size / 1024:.1f} KiB)", file=log)
    print("=========================================================================", file=log)


def main():
    ensure_qnn_env(reexec=True)

    ap = argparse.ArgumentParser(description="hex-vsr: Hexagon HTP v73 + Adreno X1-45 Real-Time Video Super-Resolution")
    ap.add_argument("--input", type=Path, help="Input video file or stream URL")
    ap.add_argument("--output", type=Path, help="Output upscaled MP4/MKV path")
    ap.add_argument("--res", choices=["540p", "720p"], default="540p", help="NPU input resolution (2x SR output)")
    ap.add_argument("--out-size", default="1920x1080", help="Target output WxH (e.g. 1920x1200 for OLED)")
    ap.add_argument("--sharpness", type=float, default=0.65, help="Adreno RCAS sharpness [0.0..1.0]")
    ap.add_argument("--no-temporal", action="store_true", help="Disable 3x3 AABB temporal stabilizer")
    ap.add_argument("--no-gpu-post", action="store_true", help="Bypass Adreno GLES3 RCAS pass")
    ap.add_argument("--split", type=float, default=-1.0, help="A/B split screen X fraction [0..1], <0 off")
    ap.add_argument("--max-frames", type=int, default=0, help="Limit frames (0 = all)")
    ap.add_argument("--raw-stdout", action="store_true", help="Write raw RGB24 frames to stdout (for mpv pipe)")
    ap.add_argument("--demo", action="store_true", help="Generate synthetic H.264 clip and benchmark full pipeline")
    args = ap.parse_args()

    out_w, out_h = (int(x) for x in args.out_size.lower().split("x"))

    if args.demo:
        with tempfile.TemporaryDirectory(prefix="hex_vsr_demo_") as td:
            in_mp4 = Path(td) / "demo_in.mp4"
            out_mp4 = args.output or Path("/opt/hexrt/build/hex_vsr_demo_out.mp4")
            dw, dh = (1280, 720) if args.res == "720p" else (960, 540)
            frames = args.max_frames if args.max_frames > 0 else 90
            generate_demo_clip(in_mp4, dw, dh, frames=frames)
            run_vsr_pipeline(
                in_mp4, out_mp4, res_mode=args.res, out_w=out_w, out_h=out_h,
                sharpness=args.sharpness, temporal=not args.no_temporal,
                split_x=args.split, use_gpu_post=not args.no_gpu_post,
                max_frames=frames, raw_stdout=False,
            )
        return

    if not args.input:
        ap.error("--input or --demo is required")

    run_vsr_pipeline(
        args.input, args.output, res_mode=args.res, out_w=out_w, out_h=out_h,
        sharpness=args.sharpness, temporal=not args.no_temporal,
        split_x=args.split, use_gpu_post=not args.no_gpu_post,
        max_frames=args.max_frames, raw_stdout=args.raw_stdout,
    )


if __name__ == "__main__":
    main()
