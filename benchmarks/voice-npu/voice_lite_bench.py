#!/usr/bin/env python3
"""Benchmark Omarchy's stock voice-lite (Parakeet TDT 0.6B INT8 + sherpa-onnx)
on the running `omarchy models` voice server, against /tmp/ls refs.

Measures wall time (curl) + server-reported elapsed_ms, and word-level WER
with light normalization (lowercase, strip punctuation, collapse spaces).
"""
import json
import os
import re
import statistics
import subprocess
import sys

REFS = "/tmp/ls/refs.json"
URL = "http://127.0.0.1:11435/v1/audio/transcriptions"
KEYFILE = os.environ.get(
    "OMARCHY_LOCAL_AI_KEYFILE",
    os.path.expanduser("~/.config/omarchy/agent-local/key"),
)


def norm(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return [w for w in s.split() if w]


def wer(ref: str, hyp: str) -> tuple[int, int]:
    r, h = norm(ref), norm(hyp)
    # Levenshtein over words
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1], len(r)


def transcribe(key: str, wav: str):
    out = subprocess.run(
        [
            "curl", "-s", "-X", "POST", URL,
            "-H", f"Authorization: Bearer {key}",
            "-F", f"file=@{wav}",
            "-F", "model=parakeet-kokoro-voice",
            "-F", "response_format=json",
            "-w", "\n%{time_total}",
        ],
        capture_output=True, text=True, check=True,
    ).stdout
    body, _, t = out.rpartition("\n")
    return json.loads(body), float(t)


def main():
    refs = json.load(open(REFS))
    key = open(KEYFILE).read().strip()
    rows = []
    errs = tot = 0
    for r in refs:
        obj, wall = transcribe(key, r["wav"])
        e, n = wer(r["text"], obj.get("text", ""))
        errs += e
        tot += n
        rows.append((r["id"], e, n, obj.get("elapsed_ms"), wall * 1000, obj.get("text", "")))
    print(f"{'id':>18} {'wer%':>6} {'ertot':>5} {'srv_ms':>7} {'wall_ms':>8}")
    for rid, e, n, srv, wall, _ in rows:
        print(f"{rid:>18} {100*e/n:6.1f} {e:>3}/{n:<3} {srv:7.1f} {wall:8.1f}")
    srv = [r[3] for r in rows if r[3] is not None]
    wall = [r[4] for r in rows]
    print(f"\nmean srv_ms {statistics.mean(srv):.1f}  mean wall_ms {statistics.mean(wall):.1f}")
    print(f"overall WER {100*errs/tot:.2f}%  ({errs}/{tot})")
    json.dump(
        {
            "engine": "voice-lite Parakeet TDT 0.6B INT8 (sherpa-onnx)",
            "backend": "cpu (stock omarchy voice-lite)",
            "rows": [
                {"id": rid, "wer": e / n, "srv_ms": srv, "wall_ms": wall, "text": txt}
                for rid, e, n, srv, wall, txt in rows
            ],
            "mean_srv_ms": statistics.mean(srv),
            "mean_wall_ms": statistics.mean(wall),
            "wer": errs / tot,
        },
        open("/tmp/voice_lite_results.json", "w"),
        indent=1,
    )


if __name__ == "__main__":
    main()
