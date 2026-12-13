#!/usr/bin/env python3
"""
hex-asr-server — Local OpenAI-Compatible /v1/audio/transcriptions Server on Hexagon HTP v73
Drop-in backend for Superwhisper, live dictation, Hyprland captions, and omacut auto-SRT.

Endpoints:
  GET  /health
  POST /v1/audio/transcriptions   (multipart/form-data file=@clip.wav OR raw audio/wav body)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

WHISPER_CLI = Path("/opt/hexrt/build/whisper-htp/bin/whisper-cli")
HEX_ASR_DAEMON = Path("/opt/hexrt/build/hex-asr-daemon")
DEFAULT_MODEL = Path("/opt/hexrt/models/ggml-parakeet-tdt-0.6b-v3-q4_0.bin")
WHISPER_DEFAULT_MODEL = Path("/opt/hexrt/models/ggml-tiny.en.bin")
HEX_LIB_DIR = Path("/opt/tries/llama-snapdragon/llama-b13083/lib")


def _try_warm_daemon(wav_path: Path, port: int = 8089) -> dict | None:
    """Fast path: hit the already-warm persistent native C++ hex-asr-daemon on Hexagon HTP v73."""
    import urllib.request

    url = f"http://127.0.0.1:{port}/v1/audio/transcriptions"
    try:
        req = urllib.request.Request(
            url,
            data=wav_path.read_bytes(),
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def run_whisper_htp(wav_path: Path, model_path: Path, output_srt: bool = False, use_npu: bool = True) -> dict:
    # Fast path 1: use persistent warm native Parakeet HTP v73 daemon (~90-160 ms, 67x RT!)
    if use_npu and "parakeet" in model_path.name:
        warm = _try_warm_daemon(wav_path)
        if warm and "text" in warm:
            return warm
        if HEX_ASR_DAEMON.exists():
            t0 = time.perf_counter()
            res = subprocess.run(
                [str(HEX_ASR_DAEMON), "--selftest", "-m", str(model_path), str(wav_path)],
                capture_output=True, text=True, timeout=120, check=True,
            )
            data = json.loads(res.stdout)
            r0 = data["results"][0]
            return {
                "text": r0["text"],
                "segments": [],
                "srt": f"1\n00:00:00,000 --> 00:00:{int(r0['audio_s']):02d},000\n{r0['text']}\n\n",
                "elapsed_ms": round(r0["asr_ms"], 2),
                "backend": "hexagon-htp-v73",
                "engine": "parakeet-tdt-0.6b-v3",
                "model": model_path.name,
            }

    if "parakeet" in model_path.name and not WHISPER_CLI.exists():
        raise RuntimeError("hex-asr-daemon not built")
    if "parakeet" in model_path.name:
        model_path = WHISPER_DEFAULT_MODEL

    env = os.environ.copy()
    env["DSPQUEUE_QUEUE_MONITOR"] = "2"
    env["ADSP_LIBRARY_PATH"] = f"{HEX_LIB_DIR};/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp"
    env["LD_LIBRARY_PATH"] = f"{HEX_LIB_DIR}:{env.get('LD_LIBRARY_PATH', '')}"

    with tempfile.TemporaryDirectory(prefix="hex_asr_") as td:
        out_base = Path(td) / "out"
        cmd = [
            str(WHISPER_CLI),
            "-m", str(model_path),
            "-f", str(wav_path),
            "-t", "4",
            "-of", str(out_base),
            "-oj",
        ]
        if output_srt:
            cmd.append("-osrt")
        if not use_npu:
            cmd.append("-ng")

        t0 = time.perf_counter()
        res = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=120)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        if res.returncode != 0:
            raise RuntimeError(f"whisper-cli failed ({res.returncode}): {res.stderr[-500:]}")

        jpath = Path(f"{out_base}.json")
        data = json.loads(jpath.read_text()) if jpath.exists() else {}
        segs = data.get("transcription", [])
        text = " ".join(s.get("text", "").strip() for s in segs).strip()
        srt_path = Path(f"{out_base}.srt")
        srt_text = srt_path.read_text() if srt_path.exists() else ""
        return {
            "text": text,
            "segments": segs,
            "srt": srt_text,
            "elapsed_ms": round(elapsed_ms, 2),
            "backend": "hexagon-htp-v73" if use_npu else "oryon-cpu",
            "model": model_path.name,
        }


class AsrHandler(BaseHTTPRequestHandler):
    model_path: Path = DEFAULT_MODEL

    def log_message(self, fmt, *args):
        pass

    def _send_json(self, code: int, obj: dict):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json(200, {
                "status": "ok",
                "backend": "hexagon-htp-v73",
                "model": self.model_path.name,
                "whisper_cli": str(WHISPER_CLI),
            })
            return
        self._send_json(404, {"error": "not found"})

    def do_POST(self):
        if not self.path.startswith("/v1/audio/transcriptions"):
            self._send_json(404, {"error": "not found"})
            return

        length = int(self.headers.get("Content-Length", "0"))
        raw_body = self.rfile.read(length)
        ctype = self.headers.get("Content-Type", "")
        want_srt = False
        audio_bytes = raw_body

        if "multipart/form-data" in ctype:
            # Lightweight multipart extraction without deprecated cgi dependency
            boundary = None
            for part in ctype.split(";"):
                part = part.strip()
                if part.startswith("boundary="):
                    boundary = part.split("=", 1)[1].strip('"').encode()
            if boundary:
                for chunk in raw_body.split(b"--" + boundary):
                    if b"Content-Disposition" not in chunk:
                        continue
                    hdr, _, payload = chunk.partition(b"\r\n\r\n")
                    payload = payload.rstrip(b"\r\n")
                    if b'name="file"' in hdr:
                        audio_bytes = payload
                    elif b'name="response_format"' in hdr and b"srt" in payload:
                        want_srt = True

        with tempfile.TemporaryDirectory(prefix="hex_asr_req_") as td:
            in_file = Path(td) / "input.bin"
            wav_file = Path(td) / "input_16k.wav"
            in_file.write_bytes(audio_bytes)
            # Normalize any uploaded audio (mp3/ogg/m4a/wav) to 16 kHz mono PCM WAV
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", str(in_file), "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le", str(wav_file)],
                check=True, timeout=30,
            )
            result = run_whisper_htp(wav_file, self.model_path, output_srt=want_srt, use_npu=True)
            if want_srt:
                body = result["srt"].encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            else:
                self._send_json(200, result)


def main():
    ap = argparse.ArgumentParser(description="hex-asr-server: Hexagon HTP v73 OpenAI /v1/audio/transcriptions daemon")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8089)
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--selftest", type=Path, help="Transcribe one audio file and exit (no socket bind)")
    args = ap.parse_args()

    if args.selftest:
        res = run_whisper_htp(args.selftest, args.model, output_srt=True, use_npu=True)
        print(json.dumps({"text": res["text"], "elapsed_ms": res["elapsed_ms"], "backend": res["backend"]}, indent=2))
        return

    AsrHandler.model_path = args.model
    srv = ThreadingHTTPServer((args.host, args.port), AsrHandler)
    print(f"[hex-asr-server] Listening on http://{args.host}:{args.port}/v1/audio/transcriptions (Hexagon HTP v73, model={args.model.name})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
