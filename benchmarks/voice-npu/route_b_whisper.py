#!/usr/bin/env python3
"""Route B: whisper.cpp tiny.en on Hexagon HTP v73 vs CPU (-ng).
Usage: route_b_whisper.py <wav> [<wav> ...]"""
import os, re, subprocess, sys, time, json

WHISPER = "/opt/hexrt/build/whisper-htp/bin/whisper-cli"
MODEL = os.environ.get("WHISPER_MODEL", "/opt/hexrt/models/ggml-tiny.en.bin")
HEXLIB = "/opt/tries/llama-snapdragon/llama-b13083/lib"
RESULT_OUT = os.environ.get("RESULT_OUT", "/opt/hexrt/benchmarks/voice-npu/route_b_results.json")

def run(wav, npu):
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = HEXLIB + ":" + env.get("LD_LIBRARY_PATH", "")
    if npu:
        env["DSPQUEUE_QUEUE_MONITOR"] = "2"
        env["ADSP_LIBRARY_PATH"] = f"{HEXLIB}:/usr/lib/dsp/cdsp"
    cmd = [WHISPER, "-m", MODEL, "-f", wav, "-t", "4", "-oj", "-of", "/tmp/wb_out"]
    if not npu:
        cmd.append("-ng")
    t0 = time.perf_counter()
    p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=180)
    wall = time.perf_counter() - t0
    out = p.stdout + p.stderr
    try:
        j = json.load(open("/tmp/wb_out.json"))
        text = " ".join(s.get("text","").strip() for s in j.get("transcription",[])).strip()
    except Exception:
        text = " ".join(l.strip() for l in p.stdout.splitlines() if l.strip() and not l.startswith("["))
    def grab(k):
        m = re.search(rf"{k}\s*=\s*([\d.]+) ms", out)
        return float(m.group(1)) if m else None
    timings = {k: grab(k) for k in ["encode time","decode time","total time","load time","mel time"]}
    return {"backend": "htp-v73" if npu else "cpu", "wav": os.path.basename(wav),
            "wall_s": round(wall,4), "text": text, **{k.replace(" ","_"):v for k,v in timings.items()}}

if __name__ == "__main__":
    rows = []
    for wav in sys.argv[1:]:
        for npu in (True, False):
            try:
                r = run(wav, npu); rows.append(r); print(json.dumps(r))
            except Exception as e:
                print(json.dumps({"wav":os.path.basename(wav),"backend":"htp" if npu else "cpu","error":str(e)[:200]}))
    json.dump(rows, open(RESULT_OUT,"w"), indent=2)
