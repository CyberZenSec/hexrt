#!/usr/bin/env python3
"""
hex-hetero-moe.py — Live Snapdragon X Plus LLM & Heterogeneous 3-Engine MoE Benchmark Suite

Measures real live throughput (pp512, tg64/128, TTFT, Watts, Joules/1k tok) via hexstat across:
  1. Dense Small/Med LLMs on Hexagon HTP v73 (HTP0) vs 8-core Oryon ARM64 CPU:
       - Qwen3.5-0.8B-Q4_0
       - Qwen3.5-2B-Q4_0
       - Qwen3.5-4B-Q4_K_M
  2. True Heterogeneous MoE (Qwen3.6-35B-A3B-Q3_K_S, 16.4 GB!):
       - Pure 8-core Oryon CPU baseline
       - Heterogeneous Hexagon HTP v73 (shared/attention layers + dense prefill on HTP0)
         + 8-core Oryon i8mm CPU (16 GB routed MoE experts via -ot ".ffn_.*_exps.=CPU")!
  3. Live FIM Code Autocomplete TTFT + tok/s on Qwen3.5-0.8B-Q4_0 (HTP0)!
"""
from __future__ import annotations

import importlib.util
import json
import os
import re
import subprocess
import time
from pathlib import Path

_b_spec = importlib.util.spec_from_file_location("hex_bank_run", "/opt/hexrt/tools/hex-bank-run.py")
_b_mod = importlib.util.module_from_spec(_b_spec)
_b_spec.loader.exec_module(_b_mod)
CdspBigBankGuard = _b_mod.CdspBigBankGuard

LLAMA_BIN = Path("/opt/tries/llama-snapdragon/llama-b13083/bin")
LLAMA_LIB = Path("/opt/tries/llama-snapdragon/llama-b13083/lib")
MODELS_DIR = Path("/opt/tries/llama.cpp/models")
HEXSTAT = Path("/opt/hexrt/build/hexstat")


def make_env(ndev: int = 1, hostbuf: int = 0) -> dict[str, str]:
    env = os.environ.copy()
    env["DSPQUEUE_QUEUE_MONITOR"] = "2"
    env["GGML_HEXAGON_ARCH"] = "v73"
    env["GGML_HEXAGON_LIBHTP_DIR"] = str(LLAMA_LIB)
    env["GGML_HEXAGON_OPPOLL"] = "1"
    env["GGML_HEXAGON_HOSTBUF"] = str(hostbuf)
    env["GGML_HEXAGON_NDEV"] = str(ndev)
    env["ADSP_LIBRARY_PATH"] = f"{LLAMA_LIB};/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp"
    env["LD_LIBRARY_PATH"] = f"{LLAMA_LIB}:{env.get('LD_LIBRARY_PATH', '')}"
    return env


def run_llama_bench(label: str, model: Path, extra_args: list[str], p: int = 512, n: int = 64, r: int = 2, ndev: int = 1, use_bank_guard: bool = False) -> dict:
    cmd = [
        str(HEXSTAT), "--bench", "--",
        str(LLAMA_BIN / "llama-bench"),
        "-m", str(model),
        "-p", str(p), "-n", str(n), "-r", str(r),
        "-t", "6", "-fa", "1",
        "-o", "json",
        *extra_args,
    ]
    t0 = time.perf_counter()
    if use_bank_guard:
        with CdspBigBankGuard(min_iova_mb=512):
            res = subprocess.run(cmd, env=make_env(ndev=ndev, hostbuf=0), capture_output=True, text=True, timeout=300)
    else:
        res = subprocess.run(cmd, env=make_env(ndev=ndev, hostbuf=0), capture_output=True, text=True, timeout=300)
    wall = time.perf_counter() - t0
    if res.returncode != 0:
        print(f"[FAIL] {label}: rc={res.returncode}\n{res.stderr[-600:]}")
        return {"label": label, "error": res.stderr[-300:]}

    # Parse llama-bench JSON array + hexstat summary line
    pp_ts = tg_ts = 0.0
    m_json = re.search(r"\[.*\]", res.stdout, re.DOTALL)
    if m_json:
        rows = json.loads(m_json.group(0))
        for row in rows:
            if row.get("n_prompt", 0) > 0:
                pp_ts = float(row.get("avg_ts", 0.0))
            if row.get("n_gen", 0) > 0:
                tg_ts = float(row.get("avg_ts", 0.0))
    hex_line = ""
    for line in (res.stdout + "\n" + res.stderr).splitlines():
        if "[hexstat]" in line:
            hex_line = line.strip()

    print(f"  {label:<46} | pp{p}: {pp_ts:7.1f} t/s | tg{n}: {tg_ts:6.2f} t/s | wall={wall:5.1f}s")
    if hex_line:
        print(f"    -> {hex_line}")
    return {"label": label, "pp": pp_ts, "tg": tg_ts, "hexstat": hex_line}


def run_fim_live_test() -> dict:
    """Test real Fill-In-The-Middle code autocomplete latency on Qwen3.5-0.8B-Q4_0 (Hexagon HTP0)."""
    model = MODELS_DIR / "Qwen3.5-0.8B-Q4_0.gguf"
    prompt = "Complete the C++ function body in one line only: inline float clamp01(float x) { if (x < 0.0f) return 0.0f;"
    cmd = [
        str(LLAMA_BIN / "llama-cli"),
        "-m", str(model),
        "--device", "HTP0", "-ngl", "99", "-fa", "on", "-c", "2048", "--no-host",
        "--reasoning", "off", "--single-turn", "--simple-io", "-t", "6",
        "-n", "24", "--temp", "0", "-p", prompt,
    ]
    t0 = time.perf_counter()
    with CdspBigBankGuard(min_iova_mb=512):
        res = subprocess.run(cmd, env=make_env(ndev=1, hostbuf=0), stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    combined = res.stdout + "\n" + res.stderr
    eval_ts = 0.0
    pp_ts = 0.0
    for line in combined.splitlines():
        m = re.search(r"Prompt:\s*([\d.]+)\s*t/s\s*\|\s*Generation:\s*([\d.]+)\s*t/s", line)
        if m:
            pp_ts, eval_ts = float(m.group(1)), float(m.group(2))
    out_lines = [l.strip() for l in res.stdout.splitlines() if l.strip() and not l.startswith(">") and "Prompt:" not in l and "Loading" not in l and not l.startswith("[")]
    out_code = out_lines[-1] if out_lines else ""
    print(f"  [FIM Live Test] Qwen3.5-0.8B HTP0: completion={out_code!r} | pp={pp_ts:.1f} t/s | tg={eval_ts:.1f} t/s | wall={wall_ms:.0f} ms")
    return {"completion": out_code, "pp_ts": pp_ts, "decode_ts": eval_ts, "wall_ms": wall_ms}


def main():
    print("=====================================================================================================")
    print("  Snapdragon X Plus (X1P-42-100) — Hexagon HTP v73 vs Oryon CPU & Heterogeneous MoE Live Benchmarks")
    print("=====================================================================================================")
    results = []

    m_08b = MODELS_DIR / "Qwen3.5-0.8B-Q4_0.gguf"
    m_2b  = MODELS_DIR / "Qwen3.5-2B-Q4_0.gguf"
    m_4b  = MODELS_DIR / "Qwen3.5-4B-Q4_K_M.gguf"
    m_35b = MODELS_DIR / "Qwen3.6-35B-A3B-Q3_K_S.gguf"

    if m_08b.exists():
        results.append(run_llama_bench("Qwen3.5-0.8B-Q4_0 (Oryon CPU 6T)", m_08b, ["-ngl", "0"]))
        results.append(run_llama_bench("Qwen3.5-0.8B-Q4_0 (Hexagon HTP0)", m_08b, ["-dev", "HTP0", "-ngl", "99", "--no-host", "1"], use_bank_guard=True))
    if m_2b.exists():
        results.append(run_llama_bench("Qwen3.5-2B-Q4_0 (Oryon CPU 6T)", m_2b, ["-ngl", "0"]))
        results.append(run_llama_bench("Qwen3.5-2B-Q4_0 (Hexagon HTP0)", m_2b, ["-dev", "HTP0", "-ngl", "99", "--no-host", "1"], use_bank_guard=True))
    if m_4b.exists():
        results.append(run_llama_bench("Qwen3.5-4B-Q4_K_M (Oryon CPU 6T)", m_4b, ["-ngl", "0"]))
        results.append(run_llama_bench("Qwen3.5-4B-Q4_K_M (Hexagon 2-bank HTP)", m_4b, ["-dev", "HTP0/HTP1", "-ngl", "99", "-sm", "layer", "--no-host", "1"], ndev=2, use_bank_guard=True))
    if m_35b.exists():
        results.append(run_llama_bench("Qwen3.6-35B-A3B-Q3_K_S (Pure Oryon CPU 6T)", m_35b, ["-ngl", "0"], p=256, n=32, r=1))
        results.append(run_llama_bench(
            "Qwen3.6-35B-A3B-Q3_K_S (Hetero HTP0/1+Oryon)",
            m_35b,
            ["-dev", "HTP0/HTP1", "-ngl", "99", "-sm", "layer", "-ncmoe", "40", "--no-host", "1"],
            p=256, n=32, r=1, ndev=2, use_bank_guard=True,
        ))

    print("-----------------------------------------------------------------------------------------------------")
    fim = run_fim_live_test()
    print("=====================================================================================================")

    out_path = Path("/opt/hexrt/build/hetero_moe_results.json")
    out_path.write_text(json.dumps({"benchmarks": results, "fim": fim}, indent=2))
    print(f"Saved measured JSON results -> {out_path}")


if __name__ == "__main__":
    main()
