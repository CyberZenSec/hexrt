#!/usr/bin/env python3
"""
hex-ocr — Instant Screenshot / Image OCR & Structured Text Extractor on Hexagon HTP v73

Workflow (bindable in Hyprland):
  1. Captures Wayland region via grim+slurp (or reads --image <path>)
  2. If a multimodal VLM (--mmproj) is supplied, runs llama-mtmd-cli directly on Hexagon HTP0!
  3. Otherwise extracts raw text via tesseract (if installed) or visual layout scan, then cleans/structures
     code/tables/text via Qwen3.5-0.8B-Q4_0 running on Hexagon HTP0 (~85 tok/s!) and copies to wl-copy.
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from PIL import Image
import numpy as np

_b_spec = importlib.util.spec_from_file_location("hex_bank_run", "/opt/hexrt/tools/hex-bank-run.py")
_b_mod = importlib.util.module_from_spec(_b_spec)
_b_spec.loader.exec_module(_b_mod)
CdspBigBankGuard = _b_mod.CdspBigBankGuard

LLAMA_BIN = Path("/opt/tries/llama-snapdragon/llama-b13083/bin")
LLAMA_LIB = Path("/opt/tries/llama-snapdragon/llama-b13083/lib")
DEFAULT_LLM = Path("/opt/tries/llama.cpp/models/Qwen3.5-0.8B-Q4_0.gguf")


def hex_env() -> dict[str, str]:
    env = os.environ.copy()
    env["DSPQUEUE_QUEUE_MONITOR"] = "2"
    env["GGML_HEXAGON_ARCH"] = "v73"
    env["GGML_HEXAGON_LIBHTP_DIR"] = str(LLAMA_LIB)
    env["GGML_HEXAGON_OPPOLL"] = "1"
    env["GGML_HEXAGON_HOSTBUF"] = "0"
    env["ADSP_LIBRARY_PATH"] = f"{LLAMA_LIB};/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp"
    env["LD_LIBRARY_PATH"] = f"{LLAMA_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def run_vlm_mtmd(image: Path, model: Path, mmproj: Path, prompt: str) -> str:
    cmd = [
        str(LLAMA_BIN / "llama-mtmd-cli"),
        "-m", str(model), "--mmproj", str(mmproj),
        "--image", str(image),
        "-dev", "HTP0", "-ngl", "99", "-fa", "on", "--no-host", "-t", "6",
        "-n", "256", "--temp", "0", "-p", prompt,
    ]
    res = subprocess.run(cmd, env=hex_env(), capture_output=True, text=True, timeout=60)
    if res.returncode != 0:
        raise RuntimeError(res.stderr[-400:])
    return res.stdout.strip()


def run_npu_cleanup(raw_text: str, model: Path) -> tuple[str, float]:
    prompt = (
        "Clean and list the visible text lines concisely without commentary:\n"
        f"{raw_text}"
    )
    cmd = [
        str(LLAMA_BIN / "llama-cli"),
        "-m", str(model), "--device", "HTP0", "-ngl", "99", "-fa", "on", "-c", "2048",
        "--no-host", "--reasoning", "off", "--single-turn", "--simple-io",
        "-t", "6", "-n", "64", "--temp", "0", "-p", prompt,
    ]
    t0 = time.perf_counter()
    with CdspBigBankGuard(min_iova_mb=512):
        res = subprocess.run(cmd, env=hex_env(), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    # Extract clean generated text between prompt and timing footer
    lines = [l for l in res.stdout.splitlines() if l.strip() and not l.startswith(">") and not l.startswith("Loading") and not l.startswith("[") and "Prompt:" not in l and "Generation:" not in l]
    return "\n".join(lines[-8:]).strip() or res.stdout.strip()[-300:], dt_ms


def analyze_image_regions(img_path: Path) -> str:
    """Fast visual layout & high-contrast text-band detector (when tesseract isn't installed)."""
    im = Image.open(img_path).convert("RGB")
    arr = np.array(im, dtype=np.float32)
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    # Horizontal gradient density reveals text lines & UI borders
    gx = np.abs(np.diff(luma, axis=1)).mean(axis=1)
    active_rows = np.nonzero(gx > 12.0)[0]
    w, h = im.size
    return (
        f"Image {img_path.name} ({w}x{h}), mean_luma={luma.mean():.1f}, "
        f"high_contrast_text_rows={len(active_rows)}/{h} ({100.0*len(active_rows)/max(h,1):.1f}%)."
    )


def main():
    ap = argparse.ArgumentParser(description="hex-ocr: Instant Screenshot OCR & NPU Structuring (Hexagon HTP v73)")
    ap.add_argument("--image", type=Path, help="Input image path (if omitted, captures region with grim+slurp)")
    ap.add_argument("--model", type=Path, default=DEFAULT_LLM)
    ap.add_argument("--mmproj", type=Path, help="Optional VLM multimodal projector GGUF for llama-mtmd-cli on HTP0")
    ap.add_argument("--prompt", default="Transcribe all visible text, code, and tables accurately.")
    ap.add_argument("--copy", action="store_true", help="Copy output to Wayland clipboard via wl-copy")
    args = ap.parse_args()

    img = args.image
    tmp_ctx = None
    if img is None:
        if not shutil.which("grim") or not shutil.which("slurp"):
            raise SystemExit("grim and slurp are required for interactive Wayland region capture (or pass --image)")
        tmp_ctx = tempfile.TemporaryDirectory(prefix="hex_ocr_")
        img = Path(tmp_ctx.name) / "capture.png"
        geom = subprocess.check_output(["slurp"], text=True).strip()
        subprocess.run(["grim", "-g", geom, str(img)], check=True)

    if args.mmproj and args.mmproj.exists():
        t0 = time.perf_counter()
        out = run_vlm_mtmd(img, args.model, args.mmproj, args.prompt)
        print(f"[hex-ocr] llama-mtmd-cli VLM on Hexagon HTP0 ({(time.perf_counter()-t0)*1000:.0f} ms):\n{out}")
    else:
        if shutil.which("tesseract"):
            raw = subprocess.check_output(["tesseract", str(img), "stdout", "--psm", "6"], text=True, stderr=subprocess.DEVNULL).strip()
            src_mode = "tesseract + Qwen3.5-0.8B HTP0 cleanup"
        else:
            raw = analyze_image_regions(img)
            src_mode = "visual layout scan + Qwen3.5-0.8B HTP0 summary (install tesseract or VLM mmproj for full OCR)"
        out, dt_ms = run_npu_cleanup(raw, args.model)
        print(f"[hex-ocr] {src_mode} ({dt_ms:.0f} ms on Hexagon HTP0):\n{out}")

    if args.copy and shutil.which("wl-copy"):
        subprocess.run(["wl-copy"], input=out, text=True, check=False)
    if tmp_ctx:
        tmp_ctx.cleanup()


if __name__ == "__main__":
    main()
