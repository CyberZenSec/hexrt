#!/opt/hexrt/.venv/bin/python3
"""
hex-parakeet-proxy — thin Superwhisper SW_ASR_WORKER shim that forwards to the
single warm hex-asr-daemon HTTP server (127.0.0.1:8089).

Why: only one Hexagon HTP DSP session can own the Parakeet model at a time
(two instances collide with error 0x8000054d). So the model lives in
hex-asr.service; Superwhisper spawns this proxy instead of loading its own copy.
The continuous dictation tool (hex-dictate.py) talks to the same server.

Protocol: Superwhisper spawns `<worker> <model> <backend>` and speaks
newline-delimited JSON on stdin/stdout:
    {"id":N,"wav":"/abs/16k-mono.wav","language":"en","terms":[...]}
  -> {"asr_ms":...,"audio_seconds":...,"id":N,"language":"en","rms":...,"text":"..."}

Environment:
  HEX_ASR_SERVER   default http://127.0.0.1:8089
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request

SERVER = os.environ.get("HEX_ASR_SERVER", "http://127.0.0.1:8089").rstrip("/")
READY_TIMEOUT_S = float(os.environ.get("HEX_ASR_READY_TIMEOUT", "15"))


def get_json(path: str, timeout: float) -> dict:
    with urllib.request.urlopen(f"{SERVER}{path}", timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_ready(deadline: float) -> dict | None:
    t0 = time.time()
    while time.time() - t0 < deadline:
        try:
            return get_json("/health", timeout=0.5)
        except Exception:
            time.sleep(0.1)
    return None


def transcribe(wav_path: str, timeout: float = 120.0) -> dict:
    with open(wav_path, "rb") as fh:
        data = fh.read()
    req = urllib.request.Request(
        f"{SERVER}/v1/audio/transcriptions",
        data=data,
        headers={"Content-Type": "audio/wav"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def main() -> int:
    health = wait_ready(READY_TIMEOUT_S)
    if health is None:
        emit({"error": f"hex-asr-daemon not reachable at {SERVER}"})
        return 1

    emit(
        {
            "backend": "HTP",
            "engine": "parakeet-tdt-0.6b-v3",
            "ready": True,
            "threads": 4,
            "vulkan_mmvq_forced": False,
            "warm_ms": float(health.get("warm_ms", 0.0)),
            "proxy": True,
            "server": SERVER,
        }
    )

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError:
            continue

        rid = req.get("id", 0)
        wav = req.get("wav", "")
        lang = req.get("language", "en") or "en"
        if lang == "auto":
            lang = "en"

        if not wav:
            emit({"error": "missing wav", "id": rid})
            continue

        try:
            r = transcribe(wav)
            emit(
                {
                    "asr_ms": r.get("elapsed_ms", 0.0),
                    "audio_seconds": r.get("audio_seconds", 0.0),
                    "id": rid,
                    "language": lang,
                    "reused_audio_seconds": 0.0,
                    "rms": 0.0,
                    "text": r.get("text", ""),
                }
            )
        except Exception as exc:  # noqa: BLE001 - report to Superwhisper
            emit({"error": str(exc), "id": rid})

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
