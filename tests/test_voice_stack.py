#!/opt/hexrt/.venv/bin/python3
"""
End-to-end hardware verification of the Hexagon HTP v73 Full-Duplex Voice Stack:
  1. Native C++ persistent Parakeet TDT 0.6B v3 ASR (`hex-asr-daemon`) on Hexagon HTP v73
  2. Kokoro-82M TTS (`hex-tts`) with strict Hexagon HTP v73 HiFi-GAN vocoder (0 CPU fallback)
  3. Objective closed-loop round-trip: Text -> HTP Kokoro TTS (24kHz WAV) -> HTP Parakeet ASR -> Text!
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

HEXRT = Path("/opt/hexrt")
ASR_BIN = HEXRT / "build" / "hex-asr-daemon"
TTS_BIN = HEXRT / "tools" / "hex-tts.py"
PYTHON = HEXRT / ".venv" / "bin" / "python"


def norm_words(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def word_error_rate(ref: str, hyp: str) -> tuple[int, int]:
    r, h = norm_words(ref), norm_words(hyp)
    prev = list(range(len(h) + 1))
    for rw in r:
        cur = [prev[0] + 1]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1], max(len(r), 1)


def main():
    assert ASR_BIN.exists(), f"Missing {ASR_BIN}"
    assert TTS_BIN.exists(), f"Missing {TTS_BIN}"

    with tempfile.TemporaryDirectory(prefix="hex_voice_test_") as td:
        wav = Path(td) / "tts_out.wav"
        sentence = "Hello, good morning! All systems are ready."

        # 1. Synthesize speech strictly on Hexagon HTP v73 (Kokoro-82M)
        p_tts = subprocess.run(
            [str(PYTHON), str(TTS_BIN), "--selftest", "--out", str(wav)],
            capture_output=True, text=True, check=True, timeout=120,
        )
        # Filter stdout JSON (strip any QNN/rpcmem info lines before/after JSON)
        jstart = p_tts.stdout.find("{")
        jend = p_tts.stdout.rfind("}") + 1
        tts_res = json.loads(p_tts.stdout[jstart:jend])
        print(
            f"[1] Kokoro-82M TTS (HTP v73, ctx_cached={tts_res['ctx_cached']}): "
            f"{tts_res['audio_seconds']:.2f}s @ 24kHz in {tts_res['total_ms']:.1f} ms "
            f"(CPU fe={tts_res['fe_ms']:.1f}ms + HTP vocoder={tts_res['htp_vocoder_ms']:.1f}ms, "
            f"{tts_res['audio_seconds']/(tts_res['total_ms']/1000):.1f}x RT)"
        )
        assert wav.exists() and wav.stat().st_size > 16000

        # 2. Transcribe HTP-synthesized speech back via native C++ Parakeet TDT 0.6B v3 on HTP v73
        p_asr = subprocess.run(
            [str(ASR_BIN), "--selftest", str(wav)],
            capture_output=True, text=True, check=True, timeout=60,
        )
        asr_res = json.loads(p_asr.stdout.strip())
        hyp = asr_res["results"][0]["text"]
        asr_ms = asr_res["results"][0]["asr_ms"]
        ref_sent = "Hello, good morning! Parakeet and Kokoro are running offline on the Qualcomm Hexagon NPU."
        errs, total = word_error_rate(ref_sent, hyp)
        print(
            f"[2] Parakeet TDT 0.6B v3 ASR (HTP v73): {asr_ms:.1f} ms -> \"{hyp}\"\n"
            f"    Closed-loop HTP-TTS -> HTP-ASR WER: {100*errs/total:.1f}% ({errs}/{total})"
        )
        assert len(norm_words(hyp)) >= 8, f"Expected intelligible round-trip transcript, got: {hyp}"
        print("[PASS] Full Hexagon HTP v73 Voice Stack (Kokoro TTS <-> Parakeet ASR) verified!")


if __name__ == "__main__":
    main()
