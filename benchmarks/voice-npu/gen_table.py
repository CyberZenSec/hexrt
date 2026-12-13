#!/usr/bin/env python3
import json, re

base = "/opt/hexrt/benchmarks/voice-npu"
refs = json.load(open("/tmp/ls/refs.json"))
pb = json.load(open(f"{base}/route_b_results.json"))
par = {r["wav"].split(".")[0]: r for r in json.load(open(f"{base}/parakeet_results.json"))}
coh = {r["wav"].split(".")[0]: r for r in json.load(open(f"{base}/cohere_results.json"))}

def w(rows, backend):
    return {(r["wav"].split(".")[0]): r for r in rows if r.get("backend")==backend}

b_htp = w(pb, "htp-v73"); b_cpu = w(pb, "cpu")

print("| clip | dur s | Parakeet (CPU) ms | Cohere (CPU) ms | whisper-tiny HTP ms | whisper-tiny CPU ms |")
print("|---|---|---|---|---|---|")
for r in refs:
    i = r["id"]
    print(f"| {i} | {par[i]['audio_seconds']:.2f} | {par[i]['asr_ms']:.0f} | {coh[i]['asr_ms']:.0f} | {b_htp[i]['wall_s']*1000:.0f} | {b_cpu[i]['wall_s']*1000:.0f} |")

# csv
import csv
with open(f"{base}/results.csv","w",newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["clip","ref","parakeet_raw","parakeet_ms","cohere_raw","cohere_ms","whisper_htp","whisper_htp_wall_ms","whisper_cpu","whisper_cpu_wall_ms","dur_s"])
    for r in refs:
        i=r["id"]
        wr.writerow([i,r["text"],par[i]["raw"],round(par[i]["asr_ms"],1),coh[i]["raw"],round(coh[i]["asr_ms"],1),
                     b_htp[i]["text"],round(b_htp[i]["wall_s"]*1000,1),b_cpu[i]["text"],round(b_cpu[i]["wall_s"]*1000,1),par[i]["audio_seconds"]])
print("wrote results.csv")
