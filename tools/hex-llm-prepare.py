#!/usr/bin/env python3
"""
hex-llm-prepare.py — Idempotent, atomic model preparer for read-only container runtimes (e.g. omarchy-local-ai).

Packs a read-only Hugging Face BitNet safetensors directory or GGUF file from <models_dir>
into <prepared_dir>/model.hllm using pure Python + NumPy (via hex-llm-pack.py).
Safe to re-run: if <prepared_dir>/model.hllm already exists with a valid HLLM0002 header
matching the input fingerprint, it exits 0 without repacking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

HLLM_MAGIC = b"HLLM0002"
MANIFEST_NAME = "prepare-manifest.json"
OUTPUT_NAME = "model.hllm"


def _find_packer() -> Path:
    here = Path(__file__).resolve().parent
    for cand in (
        here / "hex-llm-pack.py",
        here / "hex-llm-pack",
        Path("/usr/local/bin/hex-llm-pack"),
    ):
        if cand.is_file():
            return cand
    raise FileNotFoundError("Could not locate hex-llm-pack.py / hex-llm-pack")


def _discover_source(models_dir: Path) -> Path:
    if models_dir.is_file():
        return models_dir
    if not models_dir.is_dir():
        raise FileNotFoundError(f"Models path does not exist: {models_dir}")

    # 1. Pre-packed .hllm directly inside models_dir
    hllm_files = sorted(models_dir.glob("*.hllm"))
    if hllm_files:
        return hllm_files[0]

    # 2. Hugging Face safetensors directory (root or immediate subdir)
    if (models_dir / "config.json").is_file() and any(models_dir.glob("*.safetensors")):
        return models_dir
    for sub in sorted(p for p in models_dir.iterdir() if p.is_dir()):
        if (sub / "config.json").is_file() and any(sub.glob("*.safetensors")):
            return sub

    # 3. GGUF file (root or one level deep)
    ggufs = sorted(models_dir.glob("*.gguf")) + sorted(models_dir.glob("*/*.gguf"))
    if ggufs:
        return ggufs[0]

    raise FileNotFoundError(
        f"No Hugging Face safetensors directory, .gguf, or .hllm found under {models_dir}"
    )


def _source_fingerprint(src: Path, max_seq: int | None, mode: str, scale_mode: str) -> str:
    h = hashlib.sha256()
    h.update(f"max_seq={max_seq};mode={mode};scale_mode={scale_mode}\n".encode())
    if src.is_file():
        st = src.stat()
        h.update(f"F:{src.name}:{st.st_size}\n".encode())
    else:
        for p in sorted(src.iterdir()):
            if p.is_file() and p.suffix in (".json", ".safetensors", ".model", ".txt"):
                st = p.stat()
                h.update(f"F:{p.name}:{st.st_size}\n".encode())
    return h.hexdigest()


def _valid_hllm(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 256:
        return False
    with path.open("rb") as f:
        return f.read(8) == HLLM_MAGIC


def prepare(
    models_dir: Path,
    prepared_dir: Path,
    max_seq: int | None = None,
    mode: str = "ternary",
    scale_mode: str = "auto",
) -> Path:
    src = _discover_source(models_dir)
    prepared_dir.mkdir(parents=True, exist_ok=True)
    out_path = prepared_dir / OUTPUT_NAME
    manifest_path = prepared_dir / MANIFEST_NAME
    fp = _source_fingerprint(src, max_seq, mode, scale_mode)

    if _valid_hllm(out_path) and manifest_path.is_file():
        try:
            prev = json.loads(manifest_path.read_text(encoding="utf-8"))
            if prev.get("fingerprint") == fp:
                print(f"[hex-llm-prepare] Reusing prepared model {out_path}", file=sys.stderr)
                return out_path
        except (OSError, ValueError):
            pass

    tmp_path = prepared_dir / f".{OUTPUT_NAME}.tmp.{os.getpid()}"
    try:
        if src.is_file() and src.suffix.lower() == ".hllm":
            # Atomic copy/link if source is already .hllm
            with src.open("rb") as fin, tmp_path.open("wb") as fout:
                while chunk := fin.read(4 * 1024 * 1024):
                    fout.write(chunk)
        else:
            packer = _find_packer()
            cmd = [sys.executable, str(packer), str(src), "-o", str(tmp_path), "--mode", mode, "--scale-mode", scale_mode]
            if max_seq is not None:
                cmd += ["--max-seq", str(max_seq)]
            print(f"[hex-llm-prepare] Packing {src} -> {out_path}", file=sys.stderr)
            subprocess.run(cmd, check=True)

        if not _valid_hllm(tmp_path):
            raise RuntimeError(f"Prepared output failed HLLM0002 header check: {tmp_path}")

        os.replace(tmp_path, out_path)
        tmp_manifest = prepared_dir / f".{MANIFEST_NAME}.tmp.{os.getpid()}"
        tmp_manifest.write_text(
            json.dumps({"fingerprint": fp, "source": src.name, "output": OUTPUT_NAME}) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_manifest, manifest_path)
        return out_path
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Prepare Hugging Face / GGUF weights into /prepared/model.hllm")
    ap.add_argument("models_dir", type=Path, nargs="?", default=Path("/models"),
                    help="Read-only source directory or file (default: /models)")
    ap.add_argument("prepared_dir", type=Path, nargs="?", default=Path("/prepared"),
                    help="Writable prepared output directory (default: /prepared)")
    ap.add_argument("--max-seq", type=int, default=None, help="Override max context length")
    ap.add_argument("--mode", choices=["ternary", "2bit", "q4_0"], default="ternary")
    ap.add_argument("--scale-mode", choices=["auto", "direct", "invert"], default="auto")
    args = ap.parse_args(argv)
    prepare(args.models_dir, args.prepared_dir, args.max_seq, args.mode, args.scale_mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
