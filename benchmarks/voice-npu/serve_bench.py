#!/usr/bin/env python3
"""Benchmark whisper-server HTP variants: start server with a flag set, run the
8 LibriSpeech clips, report per-clip wall time + WER.

Usage:
  serve_bench.py <label> <model> [--port P] [--env K=V ...] -- <whisper-server args...>
"""
import json
import os
import re
import subprocess
import sys
import time
import urllib.request

WAVS = [f"/tmp/ls/1272-128104-{i:04d}.wav" for i in range(8)]
HEXLIB = "/opt/tries/llama-snapdragon/llama-b13083/lib"
WS = "/opt/hexrt/build/whisper-htp/bin/whisper-server"
REFS = {r["id"]: r["text"] for r in json.load(open("/tmp/ls/refs.json"))}


def norm(s):
    s = s.lower().replace("’", "'")
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    return [w for w in s.split() if w]


def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    # Levenshtein on words
    d = [[0] * (len(h) + 1) for _ in range(len(r) + 1)]
    for i in range(len(r) + 1):
        d[i][0] = i
    for j in range(len(h) + 1):
        d[0][j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1,
                          d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    return d[len(r)][len(h)], len(r)


def post(port, wav):
    boundary = "----b"
    data = open(wav, "rb").read()
    body = b""
    for k, v in [("response_format", "json"), ("temperature", "0.0"), ("language", "en")]:
        body += (f"--{boundary}\r\nContent-Disposition: form-data; "
                 f'name="{k}"\r\n\r\n{v}\r\n').encode()
    body += (f"--{boundary}\r\nContent-Disposition: form-data; "
             f'name="file"; filename="a.wav"\r\nContent-Type: audio/wav\r\n\r\n').encode()
    body += data + b"\r\n" + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/inference", data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def main():
    label, model = sys.argv[1], sys.argv[2]
    args = sys.argv[3:]
    port = 8150
    env_extra = {}
    extra = []
    i = 0
    while i < len(args):
        if args[i] == "--port":
            port = int(args[i + 1]); i += 2
        elif args[i] == "--env":
            k, v = args[i + 1].split("=", 1); env_extra[k] = v; i += 2
        elif args[i] == "--":
            extra = args[i + 1:]; break
        else:
            i += 1
    env = os.environ.copy()
    env["LD_LIBRARY_PATH"] = HEXLIB + ":" + env.get("LD_LIBRARY_PATH", "")
    env["DSPQUEUE_QUEUE_MONITOR"] = "2"
    env["ADSP_LIBRARY_PATH"] = f"{HEXLIB}:/usr/lib/dsp/cdsp"
    env.update(env_extra)
    cmd = [WS, "-m", model, "--host", "127.0.0.1", "--port", str(port)] + extra
    log = open(f"/tmp/sb_{label}.log", "w")
    t0 = time.time()
    proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
    while True:
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
            break
        except Exception:
            if time.time() - t0 > 180 or proc.poll() is not None:
                print("server failed", label); print(open(f"/tmp/sb_{label}.log").read()[-2000:]); return
            time.sleep(0.2)
    load_s = time.time() - t0
    tot = 0.0
    errs = tots = 0
    print(f"[{label}] loaded in {load_s:.2f}s  flags={extra}")
    for w in WAVS:
        t = time.perf_counter()
        r = post(port, w)
        dt = time.perf_counter() - t
        tot += dt
        e, n = wer(REFS[os.path.basename(w)[:-4]], r.get("text", ""))
        errs += e; tots += n
        print(f"  {os.path.basename(w)[:-4]}  {dt*1000:7.0f}ms  wer={e/n*100:5.1f}%")
    print(f"[{label}] total {tot:.2f}s  mean {tot/len(WAVS)*1000:.0f}ms  WER {errs/tots*100:.2f}%")
    json.dump({"label": label, "load_s": load_s, "total_s": tot,
               "mean_ms": tot / len(WAVS) * 1000, "wer": errs / tots * 100},
              open(f"/tmp/sb_{label}.json", "w"))
    proc.terminate()
    try:
        proc.wait(10)
    except Exception:
        proc.kill()


if __name__ == "__main__":
    main()
