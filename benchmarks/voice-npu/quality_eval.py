#!/usr/bin/env python3
"""Quality eval: Parakeet TDT 0.6B v3 quantization variants on Hexagon HTP v73.

For each model, spawns `hex-asr-daemon --worker -m <model>`, waits for the ready
line, then transcribes every wav in the manifest over the NDJSON worker protocol
(the same one Superwhisper uses), and reports WER + latency.

Usage: quality_eval.py MANIFEST.json MODEL1 [MODEL2 ...]
"""
import os, sys, json, re, subprocess, unicodedata

HEXD = "/opt/hexrt"
HEXLIB = "/opt/tries/llama-snapdragon/llama-b13083/lib"
BIN = f"{HEXD}/build/hex-asr-daemon"
MODELS = {
    "q4_0": f"{HEXD}/models/ggml-parakeet-tdt-0.6b-v3-q4_0.bin",
    "q8_0": f"{HEXD}/models/ggml-parakeet-tdt-0.6b-v3-q8_0.bin",
    "f16":  f"{HEXD}/models/ggml-parakeet-tdt-0.6b-v3-f16.bin",
}

def norm(s):
    s = unicodedata.normalize("NFD", s)
    s = "".join(c for c in s if unicodedata.category(c) != "Mn")
    s = s.lower()
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return re.sub(r"\s+", " ", s).strip().split()

def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    # Levenshtein
    n, m = len(r), len(h)
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        cur = [i] + [0] * m
        for j in range(1, m + 1):
            cost = 0 if r[i-1] == h[j-1] else 1
            cur[j] = min(prev[j] + 1, cur[j-1] + 1, prev[j-1] + cost)
        prev = cur
    return prev[m], n

def run_model(tag, model_path, manifest, log):
    env = dict(os.environ)
    env["DSPQUEUE_QUEUE_MONITOR"] = "2"
    env["ADSP_LIBRARY_PATH"] = f"{HEXLIB}:/usr/lib/dsp/cdsp"
    env["LD_LIBRARY_PATH"] = f"{HEXLIB}:{env.get('LD_LIBRARY_PATH','')}"
    proc = subprocess.Popen([BIN, "--worker", "-m", model_path],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            stderr=open(log, "w"), text=True, bufsize=1, env=env)
    ready = proc.stdout.readline().strip()  # ready handshake
    results = []
    errs = words = 0
    lat = []
    for it in manifest:
        req = json.dumps({"id": it["id"], "wav": it["wav"], "language": "en", "terms": []})
        proc.stdin.write(req + "\n"); proc.stdin.flush()
        line = proc.stdout.readline().strip()
        try:
            resp = json.loads(line)
        except Exception:
            resp = {"error": line}
        text = resp.get("text", "")
        e, n = wer(it["ref"], text)
        errs += e; words += n
        ms = resp.get("asr_ms")
        if ms is not None: lat.append(ms)
        results.append({"utt": it["utt"], "speaker": it["speaker"], "ref": it["ref"],
                        "hyp": text, "wer": round(100.0*e/max(n,1), 2),
                        "asr_ms": ms})
    proc.stdin.close()
    try: proc.wait(timeout=30)
    except Exception: proc.kill()
    agg = {"model": tag, "clips": len(manifest), "words": words, "errors": errs,
           "wer_pct": round(100.0*errs/max(words,1), 3),
           "mean_ms": round(sum(lat)/len(lat), 1) if lat else None,
           "ready": ready, "per_clip": results}
    return agg

def main():
    manifest = json.load(open(sys.argv[1]))
    for tag in sys.argv[2:]:
        print(f"=== {tag} ===", flush=True)
        agg = run_model(tag, MODELS[tag], manifest, f"/tmp/lseval/{tag}.log")
        print(f"  WER {agg['wer_pct']:.2f}%  ({agg['errors']}/{agg['words']} words)  "
              f"mean {agg['mean_ms']} ms  clips {agg['clips']}", flush=True)
        json.dump(agg, open(f"/tmp/lseval/{tag}.json", "w"), indent=1)

if __name__ == "__main__":
    main()
