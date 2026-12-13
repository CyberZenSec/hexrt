#!/opt/hexrt/.venv/bin/python3
"""
hex-voice-server — Omarchy voice-model endpoint backed entirely by the Hexagon HTP.

This is a drop-in "omarchy-local-ai voice model" HTTP contract that routes:

  GET  /props                             -> capabilities (vad/turn intentionally omitted)
  POST /v1/audio/transcriptions?sample_rate=16000
                                          -> raw s16le PCM; forwards a WAV to hex-asr-daemon
                                             (Parakeet TDT 0.6B v3, Hexagon HTP v73)
  POST /v1/audio/speech                   -> OpenAI-style JSON; forwards to hex-tts
                                             (Kokoro-82M, Hexagon HTP v73) and returns
                                             raw s16le PCM + X-Sample-Rate header
  GET  /health                            -> liveness/backends

The omarchy-voice engine (Super+D / `omarchy voice`) speaks exactly this contract.
Because /props omits `vad` and `turn`, the engine uses its client-side EnergyVAD and
its own end-of-turn logic — no server-side Silero/Smart-Turn required.
See /usr/share/omarchy/default/voice/omarchy_voice/client.py.

Env:
  HEX_VOICE_HOST   default 127.0.0.1
  HEX_VOICE_PORT   default 11436
  HEX_ASR_URL      default http://127.0.0.1:8089
  HEX_TTS_URL      default http://127.0.0.1:8090
"""
from __future__ import annotations

import io
import json
import os
import sys
import urllib.error
import urllib.parse
import urllib.request
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HOST = os.environ.get("HEX_VOICE_HOST", "127.0.0.1")
PORT = int(os.environ.get("HEX_VOICE_PORT", "11436"))
ASR_URL = os.environ.get("HEX_ASR_URL", "http://127.0.0.1:8089").rstrip("/")
TTS_URL = os.environ.get("HEX_TTS_URL", "http://127.0.0.1:8090").rstrip("/")

# Kokoro v1.0 English speakers (ids 0-27), authoritative model.onnx `speaker_names` order.
ENGLISH_VOICES = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
]

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _pcm_to_wav(pcm: bytes, sample_rate: int) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm)
    return buf.getvalue()


def _wav_to_pcm(wav_bytes: bytes) -> tuple[bytes, int]:
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
            raise ValueError(
                f"unsupported WAV format channels={wf.getnchannels()} sampwidth={wf.getsampwidth()}"
            )
        return wf.readframes(wf.getnframes()), wf.getframerate()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "hex-voice/1.0"

    def log_message(self, fmt, *args):  # quieter logs
        sys.stderr.write("[hex-voice] " + (fmt % args) + "\n")

    def _send(self, code: int, ctype: str, body: bytes, extra: dict | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if body:
            self.wfile.write(body)

    def _json(self, code: int, obj: dict) -> None:
        self._send(code, "application/json", json.dumps(obj).encode("utf-8"))

    def _read_body(self) -> bytes:
        n = int(self.headers.get("Content-Length", "0") or "0")
        if n <= 0:
            return b""
        return self.rfile.read(n)

    # ---- routes -------------------------------------------------------
    def do_GET(self) -> None:
        path = urllib.parse.urlsplit(self.path).path
        if path in ("/props", "/v1/props"):
            # Deliberately advertise no vad/turn -> engine uses EnergyVAD + own turn logic.
            # Advertise Kokoro voices so `omarchy voice voice --list` can select them.
            self._json(200, {"models": {}, "voices": list(ENGLISH_VOICES)})
            return
        if path in ("/health", "/"):
            self._json(200, {"status": "ok", "engine": "hex-voice", "asr": ASR_URL, "tts": TTS_URL})
            return
        self._json(404, {"error": "not found"})

    def do_POST(self) -> None:
        split = urllib.parse.urlsplit(self.path)
        path = split.path
        if path == "/v1/audio/transcriptions":
            self._handle_transcribe(split)
        elif path == "/v1/audio/speech":
            self._handle_speech()
        else:
            self._json(404, {"error": "not found"})

    # ---- handlers -----------------------------------------------------
    def _handle_transcribe(self, split) -> None:
        try:
            q = urllib.parse.parse_qs(split.query)
            sample_rate = int((q.get("sample_rate") or ["16000"])[0])
        except ValueError:
            sample_rate = 16000
        try:
            body = self._read_body()
            if not body:
                self._json(400, {"error": "empty audio"})
                return
            wav = body if body[:4] == b"RIFF" else _pcm_to_wav(body, sample_rate)
            req = urllib.request.Request(
                ASR_URL + "/v1/audio/transcriptions",
                data=wav,
                headers={"Content-Type": "audio/wav"},
                method="POST",
            )
            with _OPENER.open(req, timeout=60) as resp:
                payload = json.loads(resp.read().decode("utf-8", errors="replace"))
            self._json(
                200,
                {
                    "text": str(payload.get("text", "")).strip(),
                    "mean_p": payload.get("mean_p"),
                },
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            self._json(502, {"error": f"asr {exc.code}: {detail}"})
        except Exception as exc:  # noqa: BLE001
            self._json(502, {"error": f"asr failed: {exc}"})

    def _handle_speech(self) -> None:
        try:
            req_obj = json.loads(self._read_body().decode("utf-8"))
        except Exception as exc:  # noqa: BLE001
            self._json(400, {"error": f"bad json: {exc}"})
            return
        text = str(req_obj.get("input") or req_obj.get("text") or "").strip()
        if not text:
            self._json(400, {"error": "missing input"})
            return
        payload = {
            "input": text,
            "voice": req_obj.get("voice", "af_heart"),
            "speed": float(req_obj.get("speed", 1.08)),
            "response_format": "pcm",
        }
        try:
            req = urllib.request.Request(
                TTS_URL + "/v1/audio/speech",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with _OPENER.open(req, timeout=60) as resp:
                wav_bytes = resp.read()
            pcm, sr = _wav_to_pcm(wav_bytes)
            self._send(
                200,
                "application/octet-stream",
                pcm,
                {"X-Sample-Rate": str(sr)},
            )
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            self._json(502, {"error": f"tts {exc.code}: {detail}"})
        except Exception as exc:  # noqa: BLE001
            self._json(502, {"error": f"tts failed: {exc}"})


def main() -> int:
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    print(
        f"[hex-voice] listening on http://{HOST}:{PORT}  asr={ASR_URL}  tts={TTS_URL}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
