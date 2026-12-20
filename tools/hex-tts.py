#!/opt/hexrt/.venv/bin/python3
"""
hex-tts — Offline Kokoro-82M Neural Text-to-Speech on Qualcomm Hexagon HTP v73

Heterogeneous Snapdragon X architecture:
  1. Text -> IPA (`kokoro_g2p`: espeak-ng if installed, else built-in zero-dep English G2P)
  2. Kokoro Frontend (`kokoro_fe_pruned.onnx`, CPU ~45-50 ms): BiLSTMs + Duration + F0/N + Harmonic Source
  3. Kokoro HiFi-GAN Vocoder Body (`kokoro_gen_body_t128_*.onnx`, STRICT 100% Hexagon HTP v73, 0 CPU fallback,
     ~70 ms per 1.60s chunk = 23x real-time with cached QNN context binary & smooth cosine overlap-add!)
  4. 9-node FP32 iSTFT Synthesis Tail (`kokoro_istft_tail_t128.onnx`, CPU 0.43 ms)

Modes:
  CLI:      hex-tts "Hello from Hexagon NPU" -o out.wav [--play]
  Read:     hex-tts --clipboard --play
  Server:   hex-tts --serve --host 127.0.0.1 --port 8090   (OpenAI POST /v1/audio/speech + GET /health)
  Selftest: hex-tts --selftest
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import threading
import time
import wave
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, "/opt/hexrt/src/core")
from hexrt_qnn import QnnHtpSession, ensure_qnn_env

ensure_qnn_env(reexec=True)

import numpy as np
import onnxruntime as ort

sys.path.insert(0, "/opt/hexrt/src/asr")
from kokoro_g2p import load_vocab, text_to_token_ids

KOKORO_DIR = Path("/opt/hexrt/models/kokoro")
GEN_CUT = [
    "/decoder/decode.3/Mul_output_0",
    "/decoder/generator/Concat_1_output_0",
    "/Slice_2_output_0",
]
POST_OUT = "/decoder/generator/conv_post/Conv_output_0"
SAMPLE_RATE = 24000
SAMPLES_PER_FRAME = 300
HAR_PER_FRAME = 60

# Authoritative speaker order from models/kokoro/model.onnx metadata `speaker_names`
# (Kokoro v1.0 multi-lang, 54 speakers). Index MUST match voices.bin row order.
VOICE_NAMES = [
    "af_alloy", "af_aoede", "af_bella", "af_heart", "af_jessica", "af_kore",
    "af_nicole", "af_nova", "af_river", "af_sarah", "af_sky",
    "am_adam", "am_echo", "am_eric", "am_fenrir", "am_liam", "am_michael",
    "am_onyx", "am_puck", "am_santa",
    "bf_alice", "bf_emma", "bf_isabella", "bf_lily",
    "bm_daniel", "bm_fable", "bm_george", "bm_lewis",
    "ef_dora", "em_alex", "ff_siwis",
    "hf_alpha", "hf_beta", "hm_omega", "hm_psi",
    "if_sara", "im_nicola",
    "jf_alpha", "jf_gongitsune", "jf_nezumi", "jf_tebukuro", "jm_kumo",
    "pf_dora", "pm_alex", "pm_santa",
    "zf_xiaobei", "zf_xiaoni", "zf_xiaoxiao", "zf_xiaoyi",
    "zm_yunjian", "zm_yunxi", "zm_yunxia", "zm_yunyang", "em_santa",
]
VOICE_ALIASES = {name: i for i, name in enumerate(VOICE_NAMES)}
# Human-friendly presets (Omarchy's engine defaults to "woman").
VOICE_ALIASES.update({
    "woman": 3,   # af_heart — warm, natural American female
    "man": 16,    # am_michael — natural American male
    "default": 3,
    # OpenAI-compatible aliases
    "alloy": 0, "echo": 12, "fable": 25, "nova": 7, "onyx": 17, "shimmer": 6,
})


def pcm_to_wav_bytes(audio_f32: np.ndarray, sr: int = SAMPLE_RATE) -> bytes:
    pcm16 = np.clip(audio_f32 * 32767.0, -32768, 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


class HexKokoroEngine:
    """Warm Kokoro-82M TTS engine with strict Hexagon HTP v73 HiFi-GAN vocoder."""

    def __init__(
        self,
        kokoro_dir: Path = KOKORO_DIR,
        chunk_t: int = 128,
        quant_mode: str = "w8a8_post16",
        perf_mode: str = "balanced",
    ):
        self.kokoro_dir = kokoro_dir
        self.chunk_t = chunk_t
        self.har_t = chunk_t * HAR_PER_FRAME + 1
        self.quant_mode = quant_mode
        self._lock = threading.Lock()

        fe_path = kokoro_dir / "kokoro_fe_pruned.onnx"
        tail_path = kokoro_dir / f"kokoro_istft_tail_t{chunk_t}.onnx"
        body_path = kokoro_dir / f"kokoro_gen_body_t{chunk_t}_{quant_mode}.onnx"
        if not (fe_path.exists() and tail_path.exists() and body_path.exists()):
            raise FileNotFoundError(
                f"Kokoro HTP artifacts missing in {kokoro_dir}. Run: "
                f"/opt/hexrt/.venv/bin/python /opt/hexrt/src/asr/export_kokoro_htp.py --mode {quant_mode}"
            )

        t0 = time.perf_counter()
        self.vocab = load_vocab(kokoro_dir / "tokens.txt")
        vb = np.frombuffer((kokoro_dir / "voices.bin").read_bytes(), dtype=np.float32)
        self.voices = vb.reshape(-1, 510, 256)

        so_fe = ort.SessionOptions()
        so_fe.intra_op_num_threads = 6
        self.s_fe = ort.InferenceSession(str(fe_path), sess_options=so_fe, providers=["CPUExecutionProvider"])

        so_tail = ort.SessionOptions()
        so_tail.intra_op_num_threads = 4
        self.s_tail = ort.InferenceSession(str(tail_path), sess_options=so_tail, providers=["CPUExecutionProvider"])

        # Dodge small/fragmented CDSP slots (<128 MiB); Kokoro-82M body is 76 MiB so it doesn't need to pin a multi-GiB LLM bank
        import importlib.util
        spec = importlib.util.spec_from_file_location("hex_bank_run", "/opt/hexrt/tools/hex-bank-run.py")
        bank_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bank_mod)
        with bank_mod.CdspBigBankGuard(min_iova_mb=128):
            self.htp_body = QnnHtpSession(
                body_path, perf_mode=perf_mode, opt_mode=3, strict_npu=True, slots=1
            )
        self.warm_ms = (time.perf_counter() - t0) * 1000.0
        self.requests = 0

    def _resolve_voice(self, voice: str | int) -> int:
        if isinstance(voice, int):
            return max(0, min(voice, self.voices.shape[0] - 1))
        if voice.isdigit():
            return max(0, min(int(voice), self.voices.shape[0] - 1))
        # Unknown names fall back to the natural female default (af_heart).
        return VOICE_ALIASES.get(voice.lower(), VOICE_ALIASES["woman"]) % self.voices.shape[0]

    def _run_htp_chunk(self, x_c: np.ndarray, har_c: np.ndarray, s_c: np.ndarray) -> np.ndarray:
        feed = {GEN_CUT[0]: x_c, GEN_CUT[1]: har_c, GEN_CUT[2]: s_c}
        for meta in self.htp_body.input_meta:
            self.htp_body.input_buf(0, meta.name)[:] = feed[meta.name]
        post = self.htp_body.run_slot(0)[POST_OUT]
        return self.s_tail.run(None, {POST_OUT: post})[0]

    def synthesize(self, text: str, voice: str | int = "af_heart", speed: float = 1.0) -> dict:
        ids, ipa = text_to_token_ids(text, self.vocab)
        tok_ids = np.array([ids], dtype=np.int64)
        vidx = self._resolve_voice(voice)
        len_idx = min(max(len(ids) - 2, 0), 509)
        style = self.voices[vidx, len_idx].reshape(1, 256).astype(np.float32, copy=True)
        spd = np.array([max(0.5, min(2.0, float(speed)))], dtype=np.float32)

        with self._lock:
            t_start = time.perf_counter()
            x_g, har_g, s_g = self.s_fe.run(None, {"tokens": tok_ids, "style": style, "speed": spd})
            t_fe = time.perf_counter()

            total_t = int(x_g.shape[-1])
            total_samples = total_t * SAMPLES_PER_FRAME
            T = self.chunk_t
            overlap = 16
            step = T - overlap

            if total_t <= T:
                x_pad = np.zeros((1, 512, T), dtype=np.float32)
                x_pad[:, :, :total_t] = x_g
                har_pad = np.zeros((1, 22, self.har_t), dtype=np.float32)
                n_har = min(har_g.shape[-1], self.har_t)
                har_pad[:, :, :n_har] = har_g[:, :, :n_har]
                audio = self._run_htp_chunk(x_pad, har_pad, s_g)[:total_samples].copy()
                n_chunks = 1
            else:
                out = np.zeros(total_samples, dtype=np.float32)
                wsum = np.zeros(total_samples, dtype=np.float32)
                ov_samp = overlap * SAMPLES_PER_FRAME
                fade_in = (0.5 - 0.5 * np.cos(np.linspace(0, np.pi, ov_samp, dtype=np.float32)))
                fade_out = 1.0 - fade_in
                n_chunks = 0

                pos = 0
                while pos < total_t:
                    end = min(pos + T, total_t)
                    cur_t = end - pos
                    x_pad = np.zeros((1, 512, T), dtype=np.float32)
                    x_pad[:, :, :cur_t] = x_g[:, :, pos:end]

                    har_start = pos * HAR_PER_FRAME
                    har_end = min(har_start + self.har_t, har_g.shape[-1])
                    har_pad = np.zeros((1, 22, self.har_t), dtype=np.float32)
                    har_pad[:, :, : har_end - har_start] = har_g[:, :, har_start:har_end]

                    chunk_audio = self._run_htp_chunk(x_pad, har_pad, s_g)[: cur_t * SAMPLES_PER_FRAME]
                    n_chunks += 1

                    w = np.ones_like(chunk_audio)
                    if pos > 0 and len(w) >= ov_samp:
                        w[:ov_samp] = fade_in
                    if end < total_t and len(w) >= ov_samp:
                        w[-ov_samp:] = fade_out

                    s0 = pos * SAMPLES_PER_FRAME
                    s1 = s0 + len(chunk_audio)
                    out[s0:s1] += chunk_audio * w
                    wsum[s0:s1] += w
                    if end >= total_t:
                        break
                    pos += step

                audio = out / np.maximum(wsum, 1e-6)

            t_end = time.perf_counter()
            self.requests += 1

        fe_ms = (t_fe - t_start) * 1000.0
        htp_ms = (t_end - t_fe) * 1000.0
        total_ms = (t_end - t_start) * 1000.0
        dur_s = len(audio) / float(SAMPLE_RATE)
        return {
            "audio": audio,
            "sample_rate": SAMPLE_RATE,
            "audio_seconds": round(dur_s, 3),
            "fe_ms": round(fe_ms, 2),
            "htp_vocoder_ms": round(htp_ms, 2),
            "total_ms": round(total_ms, 2),
            "rtf": round((total_ms / 1000.0) / max(dur_s, 1e-6), 4),
            "chunks": n_chunks,
            "ipa": ipa,
            "backend": "hexagon-htp-v73",
            "quant_mode": self.quant_mode,
        }


def run_server(engine: HexKokoroEngine, host: str, port: int):
    class TtsHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            pass

        def _send(self, code: int, ctype: str, body: bytes):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/health", "/"):
                obj = {
                    "status": "ok",
                    "engine": "kokoro-82m",
                    "backend": "hexagon-htp-v73",
                    "quant_mode": engine.quant_mode,
                    "warm_ms": round(engine.warm_ms, 1),
                    "ctx_cached": engine.htp_body.used_ctx_cache,
                    "requests": engine.requests,
                }
                self._send(200, "application/json", json.dumps(obj).encode())
                return
            self._send(404, "application/json", b'{"error":"not found"}')

        def do_POST(self):
            if not self.path.startswith("/v1/audio/speech"):
                self._send(404, "application/json", b'{"error":"not found"}')
                return
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                req = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self._send(400, "application/json", json.dumps({"error": str(e)}).encode())
                return
            text = (req.get("input") or req.get("text") or "").strip()
            if not text:
                self._send(400, "application/json", b'{"error":"missing input text"}')
                return
            voice = req.get("voice", "af_heart")
            speed = float(req.get("speed", 1.0))
            _spd_override = os.environ.get("HEX_TTS_SPEED")
            if _spd_override:
                speed = float(_spd_override)
            res = engine.synthesize(text, voice=voice, speed=speed)
            wav_bytes = pcm_to_wav_bytes(res["audio"])
            self.send_response(200)
            self.send_header("Content-Type", "audio/wav")
            self.send_header("Content-Length", str(len(wav_bytes)))
            self.send_header("X-Hex-Total-Ms", str(res["total_ms"]))
            self.send_header("X-Hex-Htp-Ms", str(res["htp_vocoder_ms"]))
            self.send_header("X-Hex-Audio-Seconds", str(res["audio_seconds"]))
            self.end_headers()
            self.wfile.write(wav_bytes)

    srv = ThreadingHTTPServer((host, port), TtsHandler)
    print(
        f"[hex-tts] Kokoro-82M warm on Hexagon HTP v73 ({engine.quant_mode}, "
        f"warm={engine.warm_ms:.0f} ms, ctx_cached={engine.htp_body.used_ctx_cache})\n"
        f"[hex-tts] Listening on http://{host}:{port}/v1/audio/speech",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


def main():
    ap = argparse.ArgumentParser(description="hex-tts: Offline Kokoro-82M TTS on Hexagon HTP v73")
    ap.add_argument("text", nargs="?", help="Text to synthesize")
    ap.add_argument("-o", "--out", type=Path, help="Output WAV path")
    ap.add_argument("--voice", default="af_heart", help="Voice name or index 0..53")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--mode", default="w8a8_post16", choices=["w8a8_post16", "w8a8", "mixed", "w8a16", "fp32"])
    ap.add_argument("--play", action="store_true", help="Play immediately via pw-play")
    ap.add_argument("--clipboard", action="store_true", help="Read text from Wayland clipboard (wl-paste)")
    ap.add_argument("--serve", action="store_true", help="Run persistent HTTP /v1/audio/speech daemon")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    engine = HexKokoroEngine(quant_mode=args.mode)

    if args.serve:
        run_server(engine, args.host, args.port)
        return

    if args.selftest:
        s = "Hello, good morning! Parakeet and Kokoro are running offline on the Qualcomm Hexagon NPU."
        _ = engine.synthesize("Warmup.", voice=args.voice, speed=args.speed)
        res = engine.synthesize(s, voice=args.voice, speed=args.speed)
        out_p = args.out or Path("/tmp/hex_tts_selftest.wav")
        out_p.write_bytes(pcm_to_wav_bytes(res["audio"]))
        summary = {k: v for k, v in res.items() if k != "audio"}
        summary["wav"] = str(out_p)
        summary["warm_ms"] = round(engine.warm_ms, 1)
        summary["ctx_cached"] = engine.htp_body.used_ctx_cache
        print(json.dumps(summary, indent=2))
        return

    text = args.text
    if args.clipboard:
        text = subprocess.run(["wl-paste", "--no-newline"], capture_output=True, text=True, check=True).stdout.strip()
    if not text:
        ap.error("provide text, --clipboard, --serve, or --selftest")

    res = engine.synthesize(text, voice=args.voice, speed=args.speed)
    wav_bytes = pcm_to_wav_bytes(res["audio"])
    if args.out:
        args.out.write_bytes(wav_bytes)
        print(
            f"[hex-tts] Synthesized {res['audio_seconds']:.2f}s @ 24kHz in {res['total_ms']:.1f} ms "
            f"(CPU fe={res['fe_ms']:.1f} ms + HTP vocoder={res['htp_vocoder_ms']:.1f} ms, "
            f"{res['audio_seconds']/(res['total_ms']/1000):.1f}x RT) -> {args.out}"
        )
    if args.play or not args.out:
        p = subprocess.Popen(["pw-play", "-"], stdin=subprocess.PIPE)
        assert p.stdin is not None
        p.stdin.write(wav_bytes)
        p.stdin.close()
        p.wait()


if __name__ == "__main__":
    main()
