#!/usr/bin/env python3
"""Route A/C via the Superwhisper daemon (Parakeet / Cohere, CPU).
Usage: run_superwhisper.py <tag> <wav>...   # tag = parakeet|cohere
Assumes the daemon is already running with the desired voiceModelID.
"""
import json, subprocess, sys, time

def sw(*args, timeout=40):
    return subprocess.run(["superwhisper", *args], capture_output=True, text=True, timeout=timeout)

def wait_done(sid, timeout=60):
    t0 = time.time()
    while time.time() - t0 < timeout:
        p = sw("status")
        try:
            st = json.loads(p.stdout)
        except Exception:
            time.sleep(0.3); continue
        last = st.get("last") or {}
        if last.get("session_id") == sid and st.get("phase") == "idle":
            return last
        time.sleep(0.3)
    return None

def main():
    tag = sys.argv[1]
    rows = []
    for wav in sys.argv[2:]:
        p = sw("transcribe", wav)
        try:
            sid = json.loads(p.stdout).get("session_id")
        except Exception:
            rows.append({"wav": wav, "error": p.stdout + p.stderr}); continue
        last = wait_done(sid)
        if not last:
            rows.append({"wav": wav, "error": "timeout"}); continue
        rows.append({
            "wav": wav.split("/")[-1],
            "model": last.get("voiceModelID"),
            "asr_ms": last.get("asr_ms"),
            "audio_seconds": last.get("audio_seconds"),
            "raw": last.get("raw"),
            "text": last.get("text"),
        })
        print(json.dumps(rows[-1]))
    json.dump(rows, open(f"/opt/hexrt/benchmarks/voice-npu/{tag}_results.json", "w"), indent=2)

if __name__ == "__main__":
    main()
