#!/usr/bin/env python3
"""Measure Superwhisper S1-Mini cleanup latency on a chosen backend config.

Runs the real pipeline (superwhisper transcribe -> poll status -> read) so the
cleanup_ms is exactly what the user feels. Backend is chosen out-of-band via
linux.cleanupGpuLayers (>=1 -> Vulkan GPU worker; 0 -> CPU worker), so switch +
restart superwhisper before invoking this script.

Usage: cleanup_bench.py LABEL OUT.json WAV [WAV...]
"""
import json
import subprocess
import sys
import time


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def status():
    p = run(["superwhisper", "status"])
    return json.loads(p.stdout)


def wait_idle(sid, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        st = status()
        last = st.get("last") or {}
        if st.get("phase") == "idle" and last.get("session_id") == sid:
            return last
        time.sleep(0.4)
    raise TimeoutError(f"session {sid} did not finish")


def transcribe_one(wav):
    p = run(["superwhisper", "transcribe", wav])
    start = json.loads(p.stdout)
    if not start.get("ok"):
        raise RuntimeError(p.stdout + p.stderr)
    return start["session_id"]


def main():
    label, out, wavs = sys.argv[1], sys.argv[2], sys.argv[3:]
    # warm-up (not recorded)
    sid = transcribe_one(wavs[0])
    wait_idle(sid)
    rows = []
    for wav in wavs:
        sid = transcribe_one(wav)
        try:
            last = wait_idle(sid)
        except TimeoutError as exc:
            print("WARN: " + str(exc), flush=True)
            continue
        row = {
            "wav": wav.split("/")[-1],
            "session_id": sid,
            "audio_seconds": last.get("audio_seconds"),
            "asr_ms": last.get("asr_ms"),
            "cleanup_ms": last.get("cleanup_ms"),
            "release_to_text_ms": last.get("release_to_text_ms"),
            "text": last.get("text"),
        }
        rows.append(row)
        print(json.dumps(row), flush=True)
    summary = {
        "label": label,
        "cleanup_gpu_layers": status()["configuration"]["linux.cleanupGpuLayers"]["value"],
        "cleanup_worker": status()["workers"].get("cleanup"),
        "rows": rows,
        "mean_cleanup_ms": sum(r["cleanup_ms"] for r in rows) / len(rows),
    }
    with open(out, "w") as f:
        json.dump(summary, f, indent=2)
    print("MEAN cleanup_ms = %.1f" % summary["mean_cleanup_ms"])


if __name__ == "__main__":
    main()
