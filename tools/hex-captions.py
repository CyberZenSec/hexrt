#!/usr/bin/env python3
"""
hex-captions — Real-Time Offline System/Mic Live Captions on Qualcomm Hexagon HTP v73
Streams PipeWire audio (or an audio/video file) in rolling 2.5s windows into Hexagon HTP v73 Whisper,
emitting crisp live captions to terminal / JSONL / Hyprland Quickshell layer-shell overlay.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
import time
import wave
from pathlib import Path

spec = importlib.util.spec_from_file_location("hex_asr_server", "/opt/hexrt/tools/hex-asr-server.py")
asr_mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(asr_mod)


def caption_file(audio_path: Path, model_path: Path, chunk_s: float = 3.0, json_out: bool = False):
    with tempfile.TemporaryDirectory(prefix="hex_cap_") as td:
        wav16 = Path(td) / "src16k.wav"
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(audio_path), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav16)],
            check=True,
        )
        with wave.open(str(wav16), "rb") as wf:
            raw = wf.readframes(wf.getnframes())
            sr = wf.getframerate()
        chunk_bytes = int(sr * chunk_s) * 2
        idx = 0
        for off in range(0, len(raw), chunk_bytes):
            seg = raw[off : off + chunk_bytes]
            if len(seg) < sr:  # <0.5s tail
                break
            cpath = Path(td) / f"c{idx}.wav"
            with wave.open(str(cpath), "wb") as wf:
                wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
                wf.writeframes(seg)
            res = asr_mod.run_whisper_htp(cpath, model_path, output_srt=False, use_npu=True)
            t_start = off / (sr * 2)
            t_end = (off + len(seg)) / (sr * 2)
            if json_out:
                print(json.dumps({"t0": round(t_start, 2), "t1": round(t_end, 2), "ms": res["elapsed_ms"], "text": res["text"]}), flush=True)
            else:
                print(f"[{t_start:5.1f}s -> {t_end:5.1f}s | {res['elapsed_ms']:5.0f} ms HTP] {res['text']}", flush=True)
            idx += 1


def caption_pipewire(model_path: Path, chunk_s: float = 2.5, source: str | None = None, json_out: bool = False):
    cmd = ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16"]
    if source:
        cmd += ["--target", source]
    cmd.append("-")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    chunk_bytes = int(16000 * chunk_s) * 2
    assert proc.stdout is not None
    with tempfile.TemporaryDirectory(prefix="hex_cap_pw_") as td:
        cpath = Path(td) / "live.wav"
        try:
            while True:
                buf = proc.stdout.read(chunk_bytes)
                if len(buf) < chunk_bytes:
                    break
                with wave.open(str(cpath), "wb") as wf:
                    wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(16000)
                    wf.writeframes(buf)
                res = asr_mod.run_whisper_htp(cpath, model_path, use_npu=True)
                if res["text"]:
                    if json_out:
                        print(json.dumps({"ts": time.time(), "ms": res["elapsed_ms"], "text": res["text"]}), flush=True)
                    else:
                        print(f"[LIVE {res['elapsed_ms']:4.0f} ms HTP] {res['text']}", flush=True)
        except KeyboardInterrupt:
            pass
        finally:
            proc.terminate()


def main():
    ap = argparse.ArgumentParser(description="hex-captions: Live Offline Captions on Hexagon HTP v73")
    ap.add_argument("--file", type=Path, help="Caption an existing audio/video file in streaming chunks")
    ap.add_argument("--source", help="PipeWire target node (e.g. default monitor for system audio captions)")
    ap.add_argument("--chunk-sec", type=float, default=3.0)
    ap.add_argument("--model", type=Path, default=asr_mod.DEFAULT_MODEL)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.file:
        caption_file(args.file, args.model, chunk_s=args.chunk_sec, json_out=args.json)
    else:
        caption_pipewire(args.model, chunk_s=args.chunk_sec, source=args.source, json_out=args.json)


if __name__ == "__main__":
    main()
