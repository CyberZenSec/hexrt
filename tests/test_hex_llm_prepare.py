#!/usr/bin/env python3
"""Unit tests for tools/hex-llm-prepare.py (runs in CI without CDSP hardware)."""

from __future__ import annotations

import importlib.util
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_prepare_module():
    spec = importlib.util.spec_from_file_location("hex_llm_prepare", ROOT / "tools" / "hex-llm-prepare.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestHexLlmPrepare(unittest.TestCase):
    def test_discover_and_reuse_hllm(self):
        mod = _load_prepare_module()
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            models = tdp / "models"
            prepared = tdp / "prepared"
            models.mkdir()
            # Minimal valid HLLM0002 blob (>= 256 bytes)
            src = models / "dummy.hllm"
            src.write_bytes(b"HLLM0002" + b"\x00" * 512)

            out1 = mod.prepare(models, prepared)
            self.assertEqual(out1, prepared / "model.hllm")
            self.assertTrue(out1.is_file())
            self.assertEqual(out1.read_bytes()[:8], b"HLLM0002")
            manifest = json.loads((prepared / "prepare-manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(manifest["source"], "dummy.hllm")

            # Re-run should be idempotent (mtime unchanged)
            mtime1 = out1.stat().st_mtime_ns
            out2 = mod.prepare(models, prepared)
            self.assertEqual(out2, out1)
            self.assertEqual(out2.stat().st_mtime_ns, mtime1)

    def test_discover_hf_subdir(self):
        mod = _load_prepare_module()
        with tempfile.TemporaryDirectory() as td:
            models = Path(td) / "models"
            sub = models / "bitnet-b1.58-2B-4T"
            sub.mkdir(parents=True)
            (sub / "config.json").write_text("{}", encoding="utf-8")
            (sub / "model.safetensors").write_bytes(b"0" * 64)
            found = mod._discover_source(models)
            self.assertEqual(found, sub)

    def test_missing_source_raises(self):
        mod = _load_prepare_module()
        with tempfile.TemporaryDirectory() as td:
            empty = Path(td) / "empty"
            empty.mkdir()
            with self.assertRaises(FileNotFoundError):
                mod._discover_source(empty)


if __name__ == "__main__":
    unittest.main()
