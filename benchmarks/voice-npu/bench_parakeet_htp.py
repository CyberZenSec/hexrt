#!/usr/bin/env python3
"""Benchmark Parakeet TDT 0.6B v3 on Hexagon HTP v73 vs Oryon CPU across the 8 LibriSpeech clips."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

REFS_PATH = Path("/tmp/ls/refs.json")
PARAKEET_CLI = Path("/opt/hexrt/build/whisper-htp/bin/parakeet-cli")
HEXLIB = "/opt/tries/llama-snapdragon/llama-b13083/lib"
BANK_RUN = Path("/opt/hexrt/tools/hex-bank-run.py")


def norm(s: str) -> list[str]:
    s = s.lower().replace("\u2019", "'")
    s = re.sub(r"[^a-z0-9' ]+", " ", s)
    return [w for w in s.split() if w]


def wer(ref: str, hyp: str) -> tuple[int, int]:
    r, h = norm(ref), norm(hyp)
    prev = list(range(len(h) + 1))
    for rw in r:
        cur = [prev[0] + 1]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1], len(r)


def run_bench(model: Path, use_htp: bool, threads: int = 4, opfusion: str = "0"):
    refs = json.loads(REFS_PATH.read_text())
    wavs = [r["wav"] for r in refs]
    cmd = []
    if use_htp:
        cmd += [sys.executable, str(BANK_RUN), "--min-mb", "1280", "--"]
    cmd += [
        "env",
        f"LD_LIBRARY_PATH={HEXLIB}:{os.environ.get('LD_LIBRARY_PATH', '')}",
        "DSPQUEUE_QUEUE_MONITOR=2",
        f"GGML_HEXAGON_LIBHTP_DIR={HEXLIB}",
        f"ADSP_LIBRARY_PATH={HEXLIB};/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp",
        f"GGML_HEXAGON_OPFUSION={opfusion}",
        str(PARAKEET_CLI),
        "-m", str(model),
        "-t", str(threads),
    ]
    if not use_htp:
        cmd.append("-ng")
    cmd += wavs

    t0 = time.perf_counter()
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        print(f"FAILED rc={p.returncode}\nSTDOUT:\n{p.stdout[-1000:]}\nSTDERR:\n{p.stderr[-2000:]}")
        raise SystemExit(p.returncode)
    wall_ms = (time.perf_counter() - t0) * 1000.0

    lines = [l.strip() for l in p.stdout.splitlines() if l.strip()]
    errs = tot = 0
    rows = []
    for r, hyp in zip(refs, lines):
        e, n = wer(r["text"], hyp)
        errs += e
        tot += n
        rows.append({"id": r["id"], "wer_pct": round(100 * e / n, 2), "e": e, "n": n, "hyp": hyp})

    def grab_last(key):
        ms = re.findall(rf"{key}\s*=\s*([\d.]+) ms", p.stderr)
        return float(ms[-1]) if ms else 0.0

    mel_ms = grab_last("mel time")
    enc_ms = grab_last("encode time")
    dec_ms = grab_last("decode time")
    pred_ms = grab_last("predict time")
    load_ms = grab_last("load time")
    core_ms = mel_ms + enc_ms + dec_ms + pred_ms
    audio_s = 86.34

    label = f"{model.name} ({'HTP v73' if use_htp else f'CPU {threads}t'})"
    print(f"\n=== {label} ===")
    for row in rows:
        print(f"  {row['id']}  wer={row['wer_pct']:5.1f}% ({row['e']}/{row['n']})  {row['hyp'][:68]}")
    print(
        f"  OVERALL WER: {100*errs/tot:.2f}% ({errs}/{tot})\n"
        f"  load={load_ms:.1f}ms | mel={mel_ms:.1f}ms | enc={enc_ms:.1f}ms | dec={dec_ms:.1f}ms | pred={pred_ms:.1f}ms\n"
        f"  8-clip core={core_ms:.1f}ms (mean {core_ms/len(refs):.1f} ms/clip, RTF={core_ms/1000/audio_s:.4f}, {audio_s/(core_ms/1000):.1f}x RT) | wall={wall_ms:.1f}ms"
    )
    return {
        "label": label,
        "model": model.name,
        "backend": "htp-v73" if use_htp else "cpu",
        "wer_pct": round(100 * errs / tot, 2),
        "errs": errs,
        "words": tot,
        "load_ms": load_ms,
        "mel_ms": mel_ms,
        "encode_ms": enc_ms,
        "decode_ms": dec_ms,
        "predict_ms": pred_ms,
        "core_total_ms": round(core_ms, 2),
        "mean_ms": round(core_ms / len(refs), 2),
        "rtf": round(core_ms / 1000.0 / audio_s, 4),
        "wall_ms": round(wall_ms, 2),
        "rows": rows,
    }


if __name__ == "__main__":
    model = Path(sys.argv[1])
    res = []
    res.append(run_bench(model, use_htp=True, threads=4, opfusion="0"))
    res.append(run_bench(model, use_htp=False, threads=8, opfusion="0"))
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(json.dumps(res, indent=2))
