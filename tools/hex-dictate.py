#!/opt/hexrt/.venv/bin/python3
"""
hex-dictate — continuous, hands-free dictation on Hexagon HTP v73.

Captures the PipeWire microphone, segments speech with an adaptive energy VAD,
streams partial hypotheses to an overlay, and inserts the committed sentence
into the focused window when you pause. One warm Parakeet TDT 0.6B v3 model
serves everything (hex-asr-daemon --serve on 127.0.0.1:8089).

Examples
--------
  hex-dictate                          # live mic, insert text with wtype
  hex-dictate --no-insert              # live mic, only print/emit events
  hex-dictate --wav clip.wav --realtime # replay a file at 1x for testing
  hex-dictate --wav clip.wav           # replay as fast as the model allows

Events are newline-delimited JSON on stdout:
  {"type":"status",...}
  {"type":"partial","text":...,"ms":...,"audio_s":...}
  {"type":"final","text":...,"ms":...,"audio_s":...,"inserted":true}
  {"type":"error","error":...}
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
import urllib.request
import wave
from pathlib import Path

import numpy as np

SAMPLE_RATE = 16000
BYTES_PER_SAMPLE = 2


def emit(obj: dict, as_json: bool) -> None:
    if as_json:
        sys.stdout.write(json.dumps(obj, separators=(",", ":")) + "\n")
        sys.stdout.flush()


def human(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def rms_of(frame: bytes) -> float:
    a = np.frombuffer(frame, dtype=np.int16).astype(np.float32) / 32768.0
    if a.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(a * a)))


def wav_bytes(pcm: bytes) -> bytes:
    import io

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm)
    return buf.getvalue()


class Server:
    def __init__(self, url: str) -> None:
        self.url = url.rstrip("/")

    def health(self, timeout: float = 1.0) -> dict | None:
        try:
            with urllib.request.urlopen(f"{self.url}/health", timeout=timeout) as r:
                return json.loads(r.read().decode())
        except Exception:
            return None

    def wait(self, deadline_s: float = 20.0) -> dict | None:
        t0 = time.time()
        while time.time() - t0 < deadline_s:
            h = self.health(0.5)
            if h:
                return h
            time.sleep(0.15)
        return None

    def transcribe_pcm(self, pcm: bytes, timeout: float = 120.0) -> tuple[str, float, float, float]:
        data = wav_bytes(pcm)
        req = urllib.request.Request(
            f"{self.url}/v1/audio/transcriptions",
            data=data,
            headers={"Content-Type": "audio/wav"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            obj = json.loads(resp.read().decode())
        return (
            (obj.get("text") or "").strip(),
            float(obj.get("elapsed_ms", 0.0)),
            float(obj.get("audio_seconds", 0.0)),
            float(obj.get("mean_p", -1.0)),
        )


class Insertter:
    def __init__(self, enabled: bool, suffix: str) -> None:
        self.enabled = enabled
        self.suffix = suffix

    def insert(self, text: str) -> bool:
        text = " ".join(text.split())
        if not text:
            return False
        if not self.enabled:
            return False
        try:
            subprocess.run(
                ["wtype", "-"],
                input=(text + self.suffix).encode(),
                check=True,
            )
            return True
        except Exception as exc:  # noqa: BLE001
            human(f"[hex-dictate] wtype failed: {exc}")
            return False


class MicSource:
    """Yield fixed-size PCM frames from parec (PulseAudio/PipeWire compat).

    Note: pw-record returns garbage (RMS ~0.35, clipped) for the internal mic
    array on this Snapdragon laptop, while parec on the same node is clean.
    """

    def __init__(self, frame_bytes: int, source: str | None) -> None:
        self.frame_bytes = frame_bytes
        self.source = source
        self.proc: subprocess.Popen | None = None
        self.q: queue.Queue[bytes | None] = queue.Queue(maxsize=512)

    def start(self) -> None:
        cmd = [
            "parec",
            "--format=s16le",
            f"--rate={SAMPLE_RATE}",
            "--channels=1",
            "--latency-msec=50",
        ]
        if self.source:
            cmd += [f"--device={self.source}"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        assert self.proc.stdout is not None
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self) -> None:
        assert self.proc is not None and self.proc.stdout is not None
        while True:
            chunk = self.proc.stdout.read(self.frame_bytes)
            if len(chunk) < self.frame_bytes:
                break
            self.q.put(chunk)
        self.q.put(None)

    def frames(self):
        while True:
            item = self.q.get()
            if item is None:
                break
            yield item

    def stop(self) -> None:
        if self.proc:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()


class WavSource:
    def __init__(self, path: Path, frame_bytes: int, realtime: bool) -> None:
        self.path = path
        self.frame_bytes = frame_bytes
        self.realtime = realtime
        with wave.open(str(path), "rb") as wf:
            if (wf.getnchannels(), wf.getsampwidth(), wf.getframerate()) != (1, 2, SAMPLE_RATE):
                raise SystemExit(f"{path}: need mono 16 kHz s16 WAV")
            self.pcm = wf.readframes(wf.getnframes())

    def frames(self):
        n = self.frame_bytes
        t0 = time.monotonic()
        for off in range(0, len(self.pcm) - n + 1, n):
            if self.realtime:
                target = t0 + off / (SAMPLE_RATE * BYTES_PER_SAMPLE)
                delay = target - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield self.pcm[off : off + n]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Continuous hands-free dictation on Hexagon HTP v73")
    ap.add_argument("--server", default="http://127.0.0.1:8089")
    ap.add_argument("--source", help="PulseAudio/PipeWire source (default: system default mic)")
    ap.add_argument("--wav", type=Path, help="Replay a WAV file instead of the mic")
    ap.add_argument("--realtime", action="store_true", help="With --wav, pace at 1x")
    ap.add_argument("--json", action="store_true", help="Emit JSONL events on stdout")
    ap.add_argument("--no-insert", action="store_true", help="Do not type into the focused window")
    ap.add_argument("--suffix", default=" ", help="Text appended after each committed sentence")
    ap.add_argument("--vad-rms", type=float, default=0.0, help="Override VAD threshold (0=auto)")
    ap.add_argument("--vad-mult", type=float, default=3.0, help="Auto threshold = noise * mult")
    ap.add_argument("--min-rms", type=float, default=0.010, help="Floor for auto VAD threshold")
    ap.add_argument("--frame-ms", type=int, default=50)
    ap.add_argument("--pre-roll-ms", type=int, default=300)
    ap.add_argument("--silence-ms", type=int, default=400, help="Pause that commits a sentence")
    ap.add_argument("--partial-ms", type=int, default=500, help="Min new audio between partials")
    ap.add_argument("--min-utt-ms", type=int, default=400)
    ap.add_argument("--max-utt-ms", type=int, default=20000, help="Force-commit long utterances")
    ap.add_argument("--calib-ms", type=int, default=300, help="Initial noise calibration")
    ap.add_argument("--dump-dir", default=os.environ.get("HEX_DICTATE_DUMP", ""),
                    help="Save each committed utterance (wav + json) here for debugging")
    ap.add_argument("--min-conf", type=float, default=float(os.environ.get("HEX_DICTATE_MIN_CONF", "0.60")),
                    help="Suppress insertion of finals whose mean token prob is below this (0 disables)")
    ap.add_argument("--quiet", action="store_true")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    as_json = args.json

    srv = Server(args.server)
    health = srv.wait(20.0)
    if health is None:
        emit({"type": "error", "error": f"hex-asr-daemon not reachable at {args.server}"}, as_json)
        human(f"[hex-dictate] server not reachable at {args.server}")
        return 1

    frame_bytes = int(SAMPLE_RATE * args.frame_ms / 1000) * BYTES_PER_SAMPLE
    pre_roll_frames = max(1, args.pre_roll_ms // args.frame_ms)
    silence_frames = max(1, args.silence_ms // args.frame_ms)
    partial_bytes = int(SAMPLE_RATE * args.partial_ms / 1000) * BYTES_PER_SAMPLE
    min_utt_bytes = int(SAMPLE_RATE * args.min_utt_ms / 1000) * BYTES_PER_SAMPLE
    max_utt_bytes = int(SAMPLE_RATE * args.max_utt_ms / 1000) * BYTES_PER_SAMPLE
    calib_frames = max(1, args.calib_ms // args.frame_ms)

    if args.wav:
        src = WavSource(args.wav, frame_bytes, args.realtime)
        human(f"[hex-dictate] replaying {args.wav}")
    else:
        src = MicSource(frame_bytes, args.source)
        src.start()  # type: ignore[attr-defined]
        human("[hex-dictate] listening on mic — speak, pause to commit. Ctrl-C to stop.")

    emit(
        {
            "type": "status",
            "state": "ready",
            "engine": "parakeet-tdt-0.6b-v3",
            "backend": "hexagon-htp-v73",
            "server": args.server,
            "warm_ms": health.get("warm_ms", 0.0),
        },
        as_json,
    )

    inserter = Insertter(not args.no_insert, args.suffix)

    calib: list[float] = []
    noise = None
    th_high = args.vad_rms if args.vad_rms > 0 else 0.015
    th_low = th_high * 0.6

    pre_roll: list[bytes] = []
    buf = bytearray()
    speaking = False
    silent_frames = 0
    onset_run = 0
    utt_start = 0.0
    last_voice_ts = 0.0
    last_partial_len = 0
    partial_count = 0
    onset_frames = max(2, 100 // args.frame_ms)  # ~100 ms of speech to start

    def update_noise(r: float) -> None:
        nonlocal noise, th_high, th_low
        if args.vad_rms > 0:
            return
        # Bootstrap from the quietest frame of the first ~300 ms so that starting
        # to speak immediately does not bias the noise floor upward.
        if len(calib) < calib_frames:
            calib.append(r)
            noise = max(0.002, min(calib))
            th_high = max(args.min_rms, noise * args.vad_mult)
            th_low = max(args.min_rms * 0.6, noise * args.vad_mult * 0.55)
            if len(calib) == calib_frames:
                human(
                    f"[hex-dictate] noise floor {noise:.4f} -> "
                    f"threshold high {th_high:.4f} low {th_low:.4f}"
                )
            return
        if noise is None:
            noise = max(0.002, r)
        if not speaking and r < th_low:
            noise = 0.98 * noise + 0.02 * r
            th_high = max(args.min_rms, noise * args.vad_mult)
            th_low = max(args.min_rms * 0.6, noise * args.vad_mult * 0.55)

    def do_final(now: float) -> None:
        nonlocal speaking, silent_frames, onset_run, last_partial_len
        raw = bytes(buf)
        try:
            text, ms, audio_s, mean_p = srv.transcribe_pcm(raw)
        except Exception as exc:  # noqa: BLE001
            emit({"type": "error", "error": str(exc)}, as_json)
            text, ms, audio_s, mean_p = "", 0.0, 0.0, -1.0
        text = " ".join(text.split())
        low_conf = args.min_conf > 0 and mean_p >= 0 and mean_p < args.min_conf
        if low_conf:
            inserted = False
            human(f"[hex-dictate] suppressed low-confidence final (mean_p={mean_p:.3f} < {args.min_conf}): {text!r}")
        else:
            inserted = inserter.insert(text)
        done = time.monotonic()
        if text:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            if args.dump_dir:
                try:
                    os.makedirs(args.dump_dir, exist_ok=True)
                    base = os.path.join(args.dump_dir, f"utt-{stamp}-{int(now*1000)%100000}")
                    with open(base + ".wav", "wb") as fh:
                        fh.write(wav_bytes(raw))
                    with open(base + ".json", "w") as fh:
                        json.dump(
                            {
                                "text": text,
                                "ms": ms,
                                "audio_s": audio_s,
                                "utt_s": round(now - utt_start, 2),
                                "inserted": inserted,
                                "mean_p": mean_p,
                                "suppressed": low_conf,
                            },
                            fh,
                        )
                    human(f"[hex-dictate] dumped {base}.wav")
                except Exception as exc:  # noqa: BLE001
                    human(f"[hex-dictate] dump failed: {exc}")
            emit(
                {
                    "type": "final",
                    "text": text,
                    "ms": round(ms, 1),
                    "audio_s": round(audio_s, 2),
                    "utt_s": round(now - utt_start, 2),
                    "latency_ms": round((done - last_voice_ts) * 1000.0, 1) if last_voice_ts else 0.0,
                    "inserted": inserted,
                    "mean_p": round(mean_p, 4),
                    "suppressed": low_conf,
                },
                as_json,
            )
            if not args.quiet and not as_json:
                human(f"  ✔ {text}")
        buf.clear()
        speaking = False
        pre_roll.clear()
        silent_frames = 0
        onset_run = 0
        last_partial_len = 0

    try:
        for frame in src.frames():  # type: ignore[union-attr]
            r = rms_of(frame)
            update_noise(r)
            now = time.monotonic()
            voiced = r >= th_high

            if not speaking:
                pre_roll.append(frame)
                if len(pre_roll) > pre_roll_frames:
                    pre_roll.pop(0)
                if voiced and len(calib) >= calib_frames:
                    onset_run += 1
                    if onset_run >= onset_frames:
                        speaking = True
                        buf = bytearray(b"".join(pre_roll))
                        pre_roll.clear()
                        silent_frames = 0
                        utt_start = now
                        last_voice_ts = now
                        last_partial_len = 0
                        partial_count = 0
                        onset_run = 0
                else:
                    onset_run = 0
                continue

            buf.extend(frame)
            if r >= th_low:
                silent_frames = 0
                last_voice_ts = now
            else:
                silent_frames += 1

            utt_bytes = len(buf)
            should_final = (
                silent_frames >= silence_frames
                or utt_bytes >= max_utt_bytes
                or (args.wav and utt_bytes >= len(getattr(src, "pcm", b"")))
            )

            if (
                not should_final
                and utt_bytes - last_partial_len >= partial_bytes
                and utt_bytes >= min_utt_bytes
                and utt_bytes <= max_utt_bytes
            ):
                # Partial hypothesis for the live overlay (not inserted).
                try:
                    text, ms, audio_s, _mean_p = srv.transcribe_pcm(bytes(buf))
                    partial_count += 1
                    last_partial_len = utt_bytes
                    emit(
                        {
                            "type": "partial",
                            "text": text,
                            "ms": round(ms, 1),
                            "audio_s": round(audio_s, 2),
                            "n": partial_count,
                        },
                        as_json,
                    )
                    if not args.quiet and not as_json:
                        human(f"  … {text}")
                except Exception as exc:  # noqa: BLE001
                    emit({"type": "error", "error": str(exc)}, as_json)

            if should_final:
                if utt_bytes < min_utt_bytes:
                    buf.clear()
                    speaking = False
                    pre_roll.clear()
                    onset_run = 0
                    continue
                do_final(now)
        if speaking and len(buf) >= min_utt_bytes:
            do_final(time.monotonic())
    except KeyboardInterrupt:
        pass
    finally:
        if isinstance(src, MicSource):
            src.stop()

    emit({"type": "status", "state": "stopped"}, as_json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
