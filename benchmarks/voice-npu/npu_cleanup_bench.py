#!/usr/bin/env python3
"""Measure the S1-Mini cleanup model on the Hexagon HTP via llama-server.

Runs the same 12-clip transcript set used by cleanup_bench.py, wrapped in the
same system prompt + control line, and records llama.cpp server timings.
Writes /tmp/cwbench/npu_nocache.json.
"""
import json
import urllib.request

URL = "http://127.0.0.1:8199/v1/chat/completions"
SYSTEM = ("You are a text normalizer for speech-to-text transcripts. The input "
          "begins with a control line specifying the styling, structure, and "
          "context settings; clean the transcript to match those settings and "
          "output only the cleaned text.")
CONTROL = "[Styling: semi-casual] [Structure: lists] [Context: general]"

rows = json.load(open("/tmp/cwbench/cpu.json"))["rows"]
out = []
for row in rows:
    user = CONTROL + "\n\n" + row["text"]
    body = json.dumps({
        "model": "s1-mini",
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user},
        ],
        "max_tokens": 128,
        "temperature": 0,
        "cache_prompt": False,
    }).encode()
    req = urllib.request.Request(URL, data=body, headers={"Content-Type": "application/json"})
    d = json.load(urllib.request.urlopen(req, timeout=300))
    t = d["timings"]
    rec = {
        "wav": row["wav"],
        "audio_seconds": row["audio_seconds"],
        "prompt_n": t["prompt_n"],
        "predicted_n": t["predicted_n"],
        "prompt_ms": t["prompt_ms"],
        "predicted_ms": t["predicted_ms"],
        "npu_cleanup_ms": t["prompt_ms"] + t["predicted_ms"],
        "text": d["choices"][0]["message"]["content"],
    }
    out.append(rec)
    print(json.dumps(rec), flush=True)

summary = {
    "label": "npu-htp",
    "rows": out,
    "mean_npu_cleanup_ms": sum(r["npu_cleanup_ms"] for r in out) / len(out),
}
json.dump(summary, open("/tmp/cwbench/npu_nocache.json", "w"), indent=2)
print("MEAN npu_cleanup_ms = %.1f" % summary["mean_npu_cleanup_ms"])
