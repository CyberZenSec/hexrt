#!/usr/bin/env python3
import json, re, statistics as st

base = "/opt/hexrt/benchmarks/voice-npu"
refs = {r["id"]: r for r in json.load(open("/tmp/ls/refs.json"))}

def norm(s):
    s = s.lower()
    s = re.sub(r"[^a-z0-9' ]", " ", s)
    s = s.replace("'", "")
    return [w for w in s.split() if w]

def wer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    # DP edit distance
    d = [[0]*(len(h)+1) for _ in range(len(r)+1)]
    for i in range(len(r)+1): d[i][0] = i
    for j in range(len(h)+1): d[0][j] = j
    for i in range(1, len(r)+1):
        for j in range(1, len(h)+1):
            d[i][j] = min(d[i-1][j]+1, d[i][j-1]+1, d[i-1][j-1]+(r[i-1]!=h[j-1]))
    return d[len(r)][len(h)], len(r)

# Results
pb = json.load(open(f"{base}/route_b_results.json"))  # 16 entries
par = json.load(open(f"{base}/parakeet_results.json"))
coh = json.load(open(f"{base}/cohere_results.json"))

def agg(rows):
    err = tot = 0
    for r in rows:
        e, n = wer(refs[r["wav"].split(".")[0]]["text"], r["text"])
        err += e; tot += n
    return 100.0*err/tot

# --- Route B: whisper tiny.en ---
b_htp = [r for r in pb if r.get("backend")=="htp-v73" and r["wav"].startswith("1272")]
b_cpu = [r for r in pb if r.get("backend")=="cpu" and r["wav"].startswith("1272")]
print("### Route B — whisper.cpp tiny.en")
for tag, rows in [("HTP v73", b_htp), ("CPU (-ng)", b_cpu)]:
    enc = [r["encode_time"] for r in rows]
    tot = [r["total_time"] for r in rows]
    wall = [r["wall_s"]*1000 for r in rows]
    print(f"{tag}: WER={agg(rows):.2f}%  encode={st.mean(enc):.1f}ms  core_total={st.mean(tot):.1f}ms  wall(proc)={st.mean(wall):.1f}ms")
print()

# --- Route A: Parakeet ---
print("### Route A — Parakeet TDT 0.6B v3 (q4)")
asr = [r["asr_ms"] for r in par]; aud=[r["audio_seconds"]*1000 for r in par]
print(f"Parakeet: WER={agg(par):.2f}%  asr_ms={st.mean(asr):.1f}  audio_ms={st.mean(aud):.1f}  RTF={st.mean(asr)/st.mean(aud):.3f}")
print()

# --- Route C: Cohere ---
print("### Route C — Cohere Transcribe (q4)")
asr = [r["asr_ms"] for r in coh]; aud=[r["audio_seconds"]*1000 for r in coh]
print(f"Cohere:   WER={agg(coh):.2f}%  asr_ms={st.mean(asr):.1f}  audio_ms={st.mean(aud):.1f}  RTF={st.mean(asr)/st.mean(aud):.3f}")
print()
total_audio = sum(r["audio_seconds"] for r in par)
print("total audio (s):", round(total_audio,2))

# --- Route B+ : large-v3-turbo on HTP vs CPU ---
import os
lt_path = f"{base}/route_b_large_turbo_results.json"
if os.path.exists(lt_path):
    lt = json.load(open(lt_path))
    print("\n### Route B+ — whisper.cpp large-v3-turbo")
    for tag, be in [("HTP v73", "htp-v73"), ("CPU (-ng)", "cpu")]:
        rows = [r for r in lt if r.get("backend")==be and r["wav"].startswith("1272")]
        if not rows:
            continue
        enc = [r["encode_time"] for r in rows]
        tot = [r["total_time"] for r in rows]
        wall = [r["wall_s"]*1000 for r in rows]
        print(f"{tag}: WER={agg(rows):.2f}%  encode={st.mean(enc):.1f}ms  core_total={st.mean(tot):.1f}ms  wall(proc)={st.mean(wall):.1f}ms")
