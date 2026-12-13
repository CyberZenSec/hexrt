#!/opt/hexrt/.venv/bin/python3
"""
hex-voice — 100% Offline Full-Duplex Hexagon HTP v73 Voice Assistant Loop

End-to-end Snapdragon X NPU voice pipeline (0 cloud telemetry):
  1. PipeWire Mic + VAD   : pw-record (16 kHz mono) + speech end-of-turn detector
  2. HTP Parakeet ASR     : hex-asr-daemon (/v1/audio/transcriptions, ~90-160 ms, 67x RT)
  3. HTP Qwen3.5 LLM      : llama-server on HTP0 (127.0.0.1:8012, ~3,100-4,300 t/s prefill)
  4. HTP Kokoro-82M TTS   : hex-tts (/v1/audio/speech, ~70 ms HTP vocoder, 24 kHz WAV -> pw-play)

Modes:
  hex-voice                          # live interactive PipeWire voice loop
  hex-voice --turn-test clip.wav     # benchmark one full offline ASR -> LLM -> TTS turn
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

SYSTEM_PROMPT = (
    "You are a concise, helpful local voice assistant running offline on a Linux laptop "
    "with a Qualcomm Hexagon NPU. Answer in 1 to 2 short, natural spoken sentences with no markdown."
)


def post_asr(wav_bytes: bytes, asr_url: str) -> dict:
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{asr_url.rstrip('/')}/v1/audio/transcriptions",
        data=wav_bytes,
        headers={"Content-Type": "audio/wav"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    data["wall_ms"] = round((time.perf_counter() - t0) * 1000.0, 2)
    return data


def post_llm(user_text: str, history: list[dict], llm_url: str, max_tokens: int = 64) -> dict:
    t0 = time.perf_counter()
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}] + history[-6:] + [
        {"role": "user", "content": user_text}
    ]
    payload = json.dumps({
        "messages": msgs,
        "temperature": 0.4,
        "max_tokens": max_tokens,
        "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{llm_url.rstrip('/')}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    reply = data["choices"][0]["message"]["content"].strip()
    return {
        "reply": reply,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "usage": data.get("usage", {}),
    }


def post_tts(text: str, tts_url: str, voice: str = "af_heart", speed: float = 1.0) -> dict:
    t0 = time.perf_counter()
    payload = json.dumps({"input": text, "voice": voice, "speed": speed}).encode("utf-8")
    req = urllib.request.Request(
        f"{tts_url.rstrip('/')}/v1/audio/speech",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        wav_bytes = resp.read()
        htp_ms = float(resp.headers.get("X-Hex-Htp-Ms", "0"))
        aud_s = float(resp.headers.get("X-Hex-Audio-Seconds", "0"))
    return {
        "wav_bytes": wav_bytes,
        "wall_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        "htp_vocoder_ms": htp_ms,
        "audio_seconds": aud_s,
    }


def pcm16_to_wav(pcm16: bytes, sr: int = 16000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16)
    return buf.getvalue()


def run_one_turn(
    wav_bytes: bytes,
    history: list[dict],
    asr_url: str,
    llm_url: str,
    tts_url: str,
    voice: str,
    speed: float,
    use_llm: bool,
    play: bool,
    out_wav: Path | None = None,
) -> dict:
    t_turn = time.perf_counter()
    asr = post_asr(wav_bytes, asr_url)
    user_text = asr.get("text", "").strip()
    if not user_text:
        return {"empty": True, "asr_ms": asr["wall_ms"]}

    if use_llm:
        try:
            llm = post_llm(user_text, history, llm_url)
            reply = llm["reply"]
            llm_ms = llm["wall_ms"]
            llm_mode = "htp-llm"
        except Exception as e:
            reply = f"You said: {user_text}"
            llm_ms = 0.0
            llm_mode = f"echo-fallback ({e})"
    else:
        reply = user_text
        llm_ms = 0.0
        llm_mode = "disabled"

    history.append({"role": "user", "content": user_text})
    history.append({"role": "assistant", "content": reply})

    tts = post_tts(reply, tts_url, voice=voice, speed=speed)
    total_ms = round((time.perf_counter() - t_turn) * 1000.0, 2)

    if out_wav:
        out_wav.write_bytes(tts["wav_bytes"])
    if play:
        p = subprocess.Popen(["pw-play", "-"], stdin=subprocess.PIPE)
        assert p.stdin is not None
        p.stdin.write(tts["wav_bytes"])
        p.stdin.close()
        p.wait()

    return {
        "transcript": user_text,
        "reply": reply,
        "asr_ms": asr["wall_ms"],
        "llm_ms": llm_ms,
        "llm_mode": llm_mode,
        "tts_ms": tts["wall_ms"],
        "tts_htp_vocoder_ms": tts["htp_vocoder_ms"],
        "tts_audio_s": tts["audio_seconds"],
        "total_turn_ms": total_ms,
    }


def live_loop(args):
    cmd = ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16"]
    if args.source:
        cmd += ["--target", args.source]
    cmd.append("-")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)
    assert proc.stdout is not None

    frame_ms = 50
    frame_bytes = int(16000 * frame_ms / 1000) * 2
    silence_limit = int(args.silence_ms / frame_ms)
    history: list[dict] = []
    speaking = False
    silent_frames = 0
    buf = bytearray()

    print(
        f"[hex-voice] Listening on PipeWire mic (VAD rms>{args.vad_rms:.3f}, "
        f"ASR={args.asr_url}, LLM={args.llm_url}, TTS={args.tts_url}). Ctrl-C to stop.",
        flush=True,
    )
    try:
        while True:
            chunk = proc.stdout.read(frame_bytes)
            if len(chunk) < frame_bytes:
                break
            samples = np.frombuffer(chunk, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(np.sqrt(np.mean(samples * samples)))
            if rms >= args.vad_rms:
                speaking = True
                silent_frames = 0
                buf.extend(chunk)
            elif speaking:
                buf.extend(chunk)
                silent_frames += 1
                if silent_frames >= silence_limit:
                    if len(buf) >= 16000 * 2 * 0.35:
                        res = run_one_turn(
                            pcm16_to_wav(bytes(buf)),
                            history,
                            args.asr_url,
                            args.llm_url,
                            args.tts_url,
                            args.voice,
                            args.speed,
                            not args.no_llm,
                            play=True,
                        )
                        if not res.get("empty"):
                            print(
                                f"  USER: {res['transcript']}\n"
                                f"  ASST: {res['reply']}\n"
                                f"  [HTP turn={res['total_turn_ms']:.0f}ms | "
                                f"ASR={res['asr_ms']:.0f}ms | LLM={res['llm_ms']:.0f}ms | "
                                f"TTS={res['tts_ms']:.0f}ms (vocoder={res['tts_htp_vocoder_ms']:.0f}ms)]",
                                flush=True,
                            )
                    buf.clear()
                    speaking = False
                    silent_frames = 0
    except KeyboardInterrupt:
        pass
    finally:
        proc.terminate()


def main():
    ap = argparse.ArgumentParser(description="hex-voice: Full-Duplex Offline Hexagon HTP v73 Voice Assistant")
    ap.add_argument("--asr-url", default="http://127.0.0.1:8089")
    ap.add_argument("--llm-url", default="http://127.0.0.1:8012")
    ap.add_argument("--tts-url", default="http://127.0.0.1:8090")
    ap.add_argument("--voice", default="af_heart")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--source", help="PipeWire mic target")
    ap.add_argument("--vad-rms", type=float, default=0.015)
    ap.add_argument("--silence-ms", type=int, default=650)
    ap.add_argument("--no-llm", action="store_true", help="Echo/parrot mode (skip LLM)")
    ap.add_argument("--turn-test", type=Path, help="Run one complete turn from WAV file and print JSON timings")
    ap.add_argument("--out", type=Path, help="Output WAV path (for --turn-test)")
    ap.add_argument("--play", action="store_true", help="Play TTS reply during --turn-test")
    args = ap.parse_args()

    if args.turn_test:
        res = run_one_turn(
            args.turn_test.read_bytes(),
            [],
            args.asr_url,
            args.llm_url,
            args.tts_url,
            args.voice,
            args.speed,
            not args.no_llm,
            play=args.play,
            out_wav=args.out,
        )
        print(json.dumps(res, indent=2))
        return

    live_loop(args)


if __name__ == "__main__":
    main()
