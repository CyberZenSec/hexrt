#!/usr/bin/env python3
"""htp-asr-worker — Superwhisper ASR-worker shim that runs whisper.cpp on the
Hexagon HTP (ggml-hexagon) instead of Superwhisper's bundled CPU/Vulkan ggml.

Superwhisper talks to its ASR worker over newline-delimited JSON on stdin/stdout:

  <- {"id":N,"wav":"/path/to/16k-mono.wav","language":"en","terms":[...]}
  -> {"id":N,"text":"...","language":"en","asr_ms":...,"audio_seconds":...}

Point Superwhisper at this script with SW_ASR_WORKER=/path/to/this/file.

It keeps a warm `whisper-server` (HTP) alive so the model loads once, not per
utterance. All worker processes share one server via a fixed local port.

Environment:
  HTP_WHISPER_BIN    whisper-server   (default: hexrt build)
  HTP_WHISPER_MODEL  ggml model       (default: large-v3-turbo)
  HTP_HEXLIB         dir with libggml-hexagon / libggml-htp-v73
  HTP_THREADS        whisper -t (default 4)
  HTP_PORT           local port (default 8141)
  HTP_LOG            append raw request lines here
"""
import atexit
import fcntl
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave

WHISPER = os.environ.get(
    "HTP_WHISPER_BIN", "/opt/hexrt/build/whisper-htp/bin/whisper-server"
)
MODEL = os.environ.get(
    "HTP_WHISPER_MODEL",
    "/opt/hexrt/models/ggml-large-v3-turbo-q8_0.bin",
)
HEXLIB = os.environ.get(
    "HTP_HEXLIB", "/opt/tries/llama-snapdragon/llama-b13083/lib"
)
THREADS = os.environ.get("HTP_THREADS", "4")
PORT = int(os.environ.get("HTP_PORT", "8141"))
LOG = os.environ.get("HTP_LOG")
SERVER_LOG = os.environ.get("HTP_SERVER_LOG", "/tmp/htp-whisper-server.log")
LOCK = "/tmp/htp-asr-server.lock"

_server = None


def emit(obj):
    sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def audio_seconds(path):
    try:
        with wave.open(path, "rb") as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 0.0


def server_env():
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = HEXLIB + ":" + env.get("LD_LIBRARY_PATH", "")
    env["DSPQUEUE_QUEUE_MONITOR"] = "2"
    env["ADSP_LIBRARY_PATH"] = f"{HEXLIB}:/usr/lib/dsp/cdsp"
    return env


def healthy(timeout=0.4):
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=timeout):
            return True
    except OSError:
        return False


def start_server():
    global _server
    with open(SERVER_LOG, "a") as lf:
        _server = subprocess.Popen(
            [WHISPER, "-m", MODEL, "-t", THREADS, "-nt", "--host", "127.0.0.1",
             "--port", str(PORT)],
            env=server_env(), stdout=lf, stderr=lf,
        )
    deadline = time.time() + 120
    while time.time() < deadline:
        if healthy():
            return
        if _server.poll() is not None:
            raise RuntimeError("whisper-server exited during startup")
        time.sleep(0.2)
    raise RuntimeError("whisper-server startup timed out")


def ensure_server():
    if healthy():
        return
    lf = open(LOCK, "w")
    try:
        fcntl.flock(lf, fcntl.LOCK_EX)
        if healthy():  # someone else won the race
            return
        start_server()
    finally:
        fcntl.flock(lf, fcntl.LOCK_UN)
        lf.close()


def _kill_server():
    if _server and _server.poll() is None:
        _server.terminate()


atexit.register(_kill_server)


def post_inference(wav, lang):
    data = open(wav, "rb").read()
    boundary = "----htpboundary"
    parts = [("language", lang or "en"), ("response_format", "json"),
             ("temperature", "0.0")]
    body = b""
    for k, v in parts:
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f'name="{k}"\r\n\r\n{v}\r\n').encode()
    body += (f"--{boundary}\r\nContent-Disposition: form-data; "
             f'name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body += data + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{PORT}/inference", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def main():
    emit({"backend": "HTP", "ready": True, "threads": int(THREADS),
          "vulkan_mmvq_forced": False, "warm_ms": 0.0})
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        if LOG:
            try:
                with open(LOG, "a") as f:
                    f.write(line + "\n")
            except OSError:
                pass
        try:
            req = json.loads(line)
        except Exception as e:  # noqa: BLE001
            emit({"error": f"parse error: {e}", "id": 0})
            continue
        rid = req.get("id", 0)
        wav = req.get("wav")
        if not wav or not os.path.isfile(wav):
            emit({"error": "audio must be mono 16kHz, at least 0.1 seconds", "id": rid})
            continue
        lang = req.get("language") or "en"
        try:
            ensure_server()
            t0 = time.perf_counter()
            res = post_inference(wav, lang)
            ms = (time.perf_counter() - t0) * 1000.0
            text = (res.get("text") or "").strip()
        except Exception as e:  # noqa: BLE001
            emit({"error": str(e)[:300], "id": rid})
            continue
        emit({
            "asr_ms": round(ms, 3),
            "audio_seconds": round(audio_seconds(wav), 3),
            "id": rid,
            "language": lang if lang not in ("auto", "") else "en",
            "reused_audio_seconds": 0.0,
            "rms": 0.0,
            "text": text,
        })


if __name__ == "__main__":
    main()
