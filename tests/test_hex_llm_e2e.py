#!/usr/bin/env python3
"""
test_hex_llm_e2e.py — End-to-End Verification for hex-llm v2 (Bare-Metal Hexagon v73 HVX LLM)

Verifies:
  1. GGUF v3 packer (native BitNet I2_S + Llama Q4_0 -> .hllm) and live CDSP execution
  2. Real Microsoft BitNet b1.58-2B-4T live OpenAI-compatible HTTP/1.1 + SSE server:
       - GET  /health
       - GET  /v1/models
       - POST /v1/completions (non-streaming)
       - POST /v1/chat/completions (non-streaming, factual coherence + tok/s check)
       - POST /v1/chat/completions (SSE streaming, incremental delta chunks + [DONE])
"""

from __future__ import annotations

import json
import os
import signal
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _hex_llm_binary() -> Path:
    """Use the binary CTest built for this build directory, falling back to build/."""
    args = sys.argv[1:]
    if "--hex-llm" in args:
        idx = args.index("--hex-llm")
        if idx + 1 < len(args):
            return Path(args[idx + 1])
    return ROOT / "build" / "hex-llm"


HEX_LLM = _hex_llm_binary()
PACKER = ROOT / "tools" / "hex-llm-pack.py"
BITNET_HLLM = Path(os.environ.get("HEXRT_BITNET_HLLM", str(ROOT / "models" / "bitnet-b1.58-2B-4T.hllm")))

# Signatures that mean "the CDSP/skel environment is unavailable" rather than
# "the runtime has a bug". Only these are allowed to turn into SKIPs.
_SKEL_UNAVAILABLE = (
    "0x8000054d",
    "open hexrt_skel failed",
    "dlopen libcdsprpc",
    "hexrt_cdsp_open",
    # Another process (LLM/ASR) can exhaust the CDSP IOVA window;
    # this is an environment condition, not a runtime regression.
    "hexrt_buf_map_cdsp",
    "CDSP IOVA full",
)


def _skel_unavailable(text: str) -> bool:
    return any(sig in text for sig in _SKEL_UNAVAILABLE)


# ---- Prerequisite checks: never abort the suite on missing deps/skel/models ----

def _check_deps() -> str | None:
    try:
        import numpy  # noqa: F401
    except ImportError:
        return "numpy not importable"
    if not HEX_LLM.exists():
        return f"hex-llm binary missing ({HEX_LLM}): build the hex-llm target first"
    if not PACKER.exists():
        return f"GGUF packer missing ({PACKER})"
    return None


def _skip_or_fail(why: str) -> None:
    """Exit 77 (SKIP) or 1 (FAIL under HEXRT_HIL_STRICT)."""
    if os.environ.get("HEXRT_HIL_STRICT"):
        print(f"FAIL: {why}", file=sys.stderr)
        sys.exit(1)
    print(f"SKIP: {why}", file=sys.stderr)
    sys.exit(77)


_dep_missing = _check_deps()
if _dep_missing:
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(_dep_missing, allow_module_level=True)
    _skip_or_fail(_dep_missing)

import numpy as np


def _write_gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _make_mini_gguf(path: Path, arch: str = "bitnet-25", use_i2s: bool = True):
    """Build a valid minimal GGUF v3 file (2 layers, d=128, ff=256, 2Q/2KV, hd=64, vocab=128)."""
    rng = np.random.default_rng(1234)
    D, DFF, V, NL, NH, NKV, HD = 128, 256, 128, 2, 2, 2, 64

    vocab = [chr(32 + i) if i < 95 else f"<tok{i}>" for i in range(V)]
    vocab[0] = "<|begin_of_text|>"
    vocab[1] = "<|end_of_text|>"
    vocab[2] = "<|eot_id|>"
    ttypes = [3, 3, 3] + [1] * (V - 3)

    kvs = [
        ("general.architecture", 8, arch),
        ("general.alignment", 4, 32),
        (f"{arch}.embedding_length", 4, D),
        (f"{arch}.block_count", 4, NL),
        (f"{arch}.attention.head_count", 4, NH),
        (f"{arch}.attention.head_count_kv", 4, NKV),
        (f"{arch}.attention.key_length", 4, HD),
        (f"{arch}.feed_forward_length", 4, DFF),
        (f"{arch}.context_length", 4, 64),
        (f"{arch}.rope.freq_base", 6, 500000.0),
        (f"{arch}.attention.layer_norm_rms_epsilon", 6, 1e-5),
        ("tokenizer.ggml.model", 8, "gpt2"),
        ("tokenizer.ggml.bos_token_id", 4, 0),
        ("tokenizer.ggml.eos_token_id", 4, 1),
        ("tokenizer.ggml.eot_token_id", 4, 2),
        ("tokenizer.ggml.tokens", (9, 8), vocab),
        ("tokenizer.ggml.token_type", (9, 4), ttypes),
        ("tokenizer.ggml.merges", (9, 8), []),
    ]

    def encode_i2_s(N: int, K: int) -> bytes:
        # Pack 128-element 4-stride blocks (codes 0=-1, 1=0, 2=+1) + 32B scale trailer
        nblk = (N * K) // 128
        raw = rng.integers(0, 3, size=(nblk, 128), dtype=np.uint8)
        packed = ((raw[:, 0:32] << 6) | (raw[:, 32:64] << 4) | (raw[:, 64:96] << 2) | raw[:, 96:128]).astype(np.uint8)
        trailer = struct.pack("<f", 0.05) + b"\x00" * 28
        return packed.tobytes() + trailer

    def encode_q4_0(N: int, K: int) -> bytes:
        nblk = (N * K) // 32
        d = np.full((nblk, 1), 0.02, dtype="<f2").view(np.uint8)
        qs = rng.integers(0, 256, size=(nblk, 16), dtype=np.uint8)
        return np.concatenate([d, qs], axis=1).tobytes()

    tensors = []  # (name, dims_gguf, gtype, payload)
    emb = rng.normal(0.0, 0.2, size=(V, D)).astype("<f4")
    tensors.append(("token_embd.weight", [D, V], 0, emb.tobytes()))
    tensors.append(("output_norm.weight", [D], 0, np.ones(D, dtype="<f4").tobytes()))

    for il in range(NL):
        tensors.append((f"blk.{il}.attn_norm.weight", [D], 0, np.ones(D, dtype="<f4").tobytes()))
        tensors.append((f"blk.{il}.ffn_norm.weight", [D], 0, np.ones(D, dtype="<f4").tobytes()))
        if "bitnet" in arch:
            tensors.append((f"blk.{il}.attn_sub_norm.weight", [D], 0, np.ones(D, dtype="<f4").tobytes()))
            tensors.append((f"blk.{il}.ffn_sub_norm.weight", [DFF], 0, np.ones(DFF, dtype="<f4").tobytes()))

        for suffix, N, K in [
            ("attn_q.weight", D, D),
            ("attn_k.weight", D, D),
            ("attn_v.weight", D, D),
            ("attn_output.weight", D, D),
            ("ffn_gate.weight", DFF, D),
            ("ffn_up.weight", DFF, D),
            ("ffn_down.weight", D, DFF),
        ]:
            if use_i2s:
                tensors.append((f"blk.{il}.{suffix}", [K, N], 36, encode_i2_s(N, K)))
            else:
                tensors.append((f"blk.{il}.{suffix}", [K, N], 2, encode_q4_0(N, K)))

    buf = bytearray()
    buf += b"GGUF"
    buf += struct.pack("<IQQ", 3, len(tensors), len(kvs))

    for k, vt, val in kvs:
        buf += _write_gguf_str(k)
        if isinstance(vt, tuple):
            buf += struct.pack("<IIQ", vt[0], vt[1], len(val))
            for item in val:
                if vt[1] == 8:
                    buf += _write_gguf_str(item)
                elif vt[1] == 4:
                    buf += struct.pack("<I", item)
        else:
            buf += struct.pack("<I", vt)
            if vt == 8:
                buf += _write_gguf_str(val)
            elif vt == 4:
                buf += struct.pack("<I", val)
            elif vt == 6:
                buf += struct.pack("<f", val)

    cur_off = 0
    rel_offs = []
    for name, dims, gtype, payload in tensors:
        cur_off = (cur_off + 31) & ~31
        rel_offs.append(cur_off)
        buf += _write_gguf_str(name)
        buf += struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", gtype, cur_off)
        cur_off += len(payload)

    pad = ((len(buf) + 31) & ~31) - len(buf)
    buf += b"\x00" * pad
    data_start = len(buf)
    for idx, (_, _, _, payload) in enumerate(tensors):
        want = data_start + rel_offs[idx]
        if want > len(buf):
            buf += b"\x00" * (want - len(buf))
        buf += payload

    path.write_bytes(buf)


def test_gguf_packer_and_cdsp():
    print("[1] Testing GGUF v3 packer (BitNet I2_S + Llama Q4_0 ternary + native Q4_0 W4A8 -> .hllm -> Hexagon v73 CDSP)...")
    with tempfile.TemporaryDirectory() as td:
        tdp = Path(td)
        for label, arch, use_i2s, mode in [
            ("bitnet-i2s", "bitnet-25", True, "ternary"),
            ("llama-q4_0-ternary", "llama", False, "ternary"),
            ("llama-q4_0-native", "llama", False, "q4_0"),
        ]:
            gpath = tdp / f"{label}.gguf"
            hpath = tdp / f"{label}.hllm"
            _make_mini_gguf(gpath, arch=arch, use_i2s=use_i2s)
            r1 = subprocess.run([sys.executable, str(PACKER), str(gpath), "-o", str(hpath), "--mode", mode],
                                capture_output=True, text=True, check=True)
            assert hpath.exists() and hpath.stat().st_size > 1024
            r2 = subprocess.run([str(HEX_LLM), "run", "-m", str(hpath), "-p", "hello world from q4_0", "-n", "4", "--temp", "0", "--max-seq", "32"],
                                capture_output=True, text=True)
            if r2.returncode != 0:
                detail = f"{r2.stderr or ''}\n{r2.stdout or ''}"
                if not _skel_unavailable(detail):
                    raise RuntimeError(
                        f"hex-llm run failed with exit {r2.returncode}:\n{detail.strip()}"
                    )
                why = f"hex-llm run failed (skel/CDSP unavailable): {detail.strip()[:200]}"
                if "pytest" in sys.modules:
                    import pytest
                    pytest.skip(why)
                _skip_or_fail(why)
            assert "hex-llm v2 Hexagon v73 Telemetry" in r2.stderr
            print(f"    {label} (mode={mode}): packed & ran on live Hexagon v73 [PASS]")


def _http_json(url: str, payload: dict | None = None, timeout: float = 30.0, api_key: str | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _http_status(url: str, api_key: str | None = None, timeout: float = 10.0) -> int:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(url, headers=headers, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status
    except urllib.error.HTTPError as exc:
        return exc.code


def test_real_bitnet_openai_server():
    if not BITNET_HLLM.exists():
        why = f"BitNet model missing ({BITNET_HLLM}): run tools/hex-llm-pack.py or download the model"
        if "pytest" in sys.modules:
            import pytest
            pytest.skip(why)
        _skip_or_fail(why)

    port = 18091
    base = f"http://127.0.0.1:{port}"
    alias = "bitnet-b1.58-2b-hexrt"
    api_key = "hexrt-test-bearer-secret-9f8e7d6c5b4a"
    print(f"[2] Starting live bare-metal Hexagon v73 OpenAI server on {base} (auth + prefix cache + 4096 ctx)...")
    with tempfile.TemporaryDirectory() as td:
        key_file = Path(td) / "api-key"
        key_file.write_text(api_key + "\n", encoding="utf-8")
        os.chmod(key_file, 0o600)
        try:
            proc = subprocess.Popen(
                [
                    str(HEX_LLM), "serve",
                    "-m", str(BITNET_HLLM),
                    "--host", "127.0.0.1",
                    "--port", str(port),
                    "--ctx-size", "4096",
                    "--alias", alias,
                    "--api-key-file", str(key_file),
                    "--idle-power-ms", "800",
                ],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
        except OSError as exc:
            why = f"cannot spawn hex-llm serve ({exc})"
            if "pytest" in sys.modules:
                import pytest
                pytest.skip(why)
            _skip_or_fail(why)

        try:
            # Wait up to 10s for /health (unauthenticated)
            health = None
            for _ in range(100):
                if proc.poll() is not None:
                    err = proc.stderr.read() if proc.stderr else ""
                    if _skel_unavailable(err):
                        why = f"hex-llm serve could not start (skel/CDSP unavailable): {err.strip()[:200]}"
                        if "pytest" in sys.modules:
                            import pytest
                            pytest.skip(why)
                        _skip_or_fail(why)
                    raise RuntimeError(f"hex-llm serve exited early:\n{err}")
                try:
                    health = _http_json(f"{base}/health", timeout=2.0)
                    break
                except Exception:
                    time.sleep(0.1)
            assert health is not None, "Server failed to become healthy"
            assert health["status"] == "ok"
            assert health["qairt"] is False
            assert health["backend"] == "bare-metal-hexagon-v73-hvx"
            assert health["max_seq"] == 4096
            print(f"    GET /health -> {health} [PASS]")

            # Auth enforcement checks (omarchy-local-ai contract)
            assert _http_status(f"{base}/v1/models") == 401
            assert _http_status(f"{base}/v1/models", api_key="wrong-key") == 401
            models = _http_json(f"{base}/v1/models", api_key=api_key)
            assert models["object"] == "list" and len(models["data"]) == 1
            assert models["data"][0]["id"] == alias
            print(f"    GET /v1/models (401 no-key/wrong-key, 200 valid key -> id={alias}) [PASS]")

            # Non-streaming /v1/chat/completions (turn 1: cold KV)
            sys_prompt = (
                "You are a concise, accurate Linux and hardware assistant running on Qualcomm Hexagon v73. "
                "Always answer factual questions directly in one short sentence without extra commentary."
            )
            turn1_msgs = [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": "What is the capital of France?"},
            ]
            chat1 = _http_json(f"{base}/v1/chat/completions", {
                "model": alias,
                "messages": turn1_msgs,
                "max_tokens": 40,
                "temperature": 0.0,
                "stream": False,
            }, api_key=api_key)
            reply1 = chat1["choices"][0]["message"]["content"]
            tps1 = chat1["timings"]["decode_tps"]
            cached1 = chat1["usage"]["prompt_tokens_details"]["cached_tokens"]
            print(f"    POST /v1/chat/completions (turn 1, cached={cached1}) -> {reply1!r} ({tps1:.1f} tok/s) [PASS]")
            assert "Paris" in reply1, f"Expected 'Paris' in reply, got: {reply1!r}"
            assert tps1 > 20.0, f"Expected > 20 tok/s, got {tps1:.1f}"
            assert cached1 == 0

            # Multi-turn prefix-cache reuse check (turn 2 shares turn 1 prefix)
            turn2_msgs = turn1_msgs + [
                {"role": "assistant", "content": reply1},
                {"role": "user", "content": "And what is the capital of Japan?"},
            ]
            chat2 = _http_json(f"{base}/v1/chat/completions", {
                "model": alias,
                "messages": turn2_msgs,
                "max_tokens": 40,
                "temperature": 0.0,
                "stream": False,
            }, api_key=api_key)
            reply2 = chat2["choices"][0]["message"]["content"]
            cached2 = chat2["usage"]["prompt_tokens_details"]["cached_tokens"]
            print(f"    POST /v1/chat/completions (turn 2, cached={cached2}/{chat2['usage']['prompt_tokens']}) -> {reply2!r} [PASS]")
            assert cached2 >= chat1["usage"]["prompt_tokens"], f"Expected prefix cache hit, got cached={cached2}"
            assert "Tokyo" in reply2, f"Expected 'Tokyo' in reply, got: {reply2!r}"

            # Non-streaming /v1/completions
            comp = _http_json(f"{base}/v1/completions", {
                "prompt": "The three primary colors are red, blue, and",
                "max_tokens": 16,
                "temperature": 0.0,
            }, api_key=api_key)
            ctext = comp["choices"][0]["text"]
            print(f"    POST /v1/completions -> {ctext!r} [PASS]")
            assert len(ctext.strip()) > 0

            # Streaming SSE /v1/chat/completions with stream_options.include_usage (omarchy-local-ai tools/bench)
            sdata = json.dumps({
                "model": alias,
                "messages": [{"role": "user", "content": [{"type": "text", "text": "Count from 1 to 5 separated by commas."}]}],
                "max_tokens": 32,
                "temperature": 0.0,
                "stream": True,
                "stream_options": {"include_usage": True},
            }).encode("utf-8")
            sreq = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=sdata,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
                method="POST",
            )
            chunks = []
            saw_done = False
            sse_usage = None
            with urllib.request.urlopen(sreq, timeout=30.0) as resp:
                assert "text/event-stream" in resp.headers.get("Content-Type", "")
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue
                    payload = line[6:]
                    if payload == "[DONE]":
                        saw_done = True
                        break
                    ev = json.loads(payload)
                    if ev.get("usage"):
                        sse_usage = ev["usage"]
                    delta = ev["choices"][0]["delta"]
                    if "content" in delta:
                        chunks.append(delta["content"])
            streamed = "".join(chunks)
            print(f"    POST /v1/chat/completions (SSE stream, {len(chunks)} chunks, usage={sse_usage}) -> {streamed!r} [PASS]")
            assert saw_done and len(chunks) >= 3 and "1" in streamed and "5" in streamed
            assert sse_usage is not None and sse_usage["prompt_tokens"] > 0 and sse_usage["completion_tokens"] >= 3

            # Idle CDSP power release + transparent auto-wake verification
            time.sleep(1.2)
            h_idle = _http_json(f"{base}/health", timeout=2.0)
            if h_idle.get("power_state") == "idle":
                wake_chat = _http_json(f"{base}/v1/chat/completions", {
                    "model": alias,
                    "messages": [{"role": "user", "content": "Say ok."}],
                    "max_tokens": 8,
                    "temperature": 0.0,
                }, api_key=api_key)
                h_wake = _http_json(f"{base}/health", timeout=2.0)
                assert h_wake.get("power_state") == "active"
                assert len(wake_chat["choices"][0]["message"]["content"]) > 0
                print(f"    Idle power release -> auto-wake verified ({wake_chat['timings']['decode_tps']:.1f} tok/s) [PASS]")

        finally:
            t_sig = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            try:
                rc = proc.wait(timeout=5)
                stop_ms = (time.monotonic() - t_sig) * 1000.0
                print(f"    SIGTERM clean exit rc={rc} in {stop_ms:.1f} ms [PASS]")
                assert rc == 0, f"Expected clean SIGTERM exit 0, got {rc}"
                assert stop_ms < 2000.0, f"SIGTERM exit too slow: {stop_ms:.1f} ms"
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise AssertionError("hex-llm serve did not exit cleanly on SIGTERM")


if __name__ == "__main__":
    test_gguf_packer_and_cdsp()
    test_real_bitnet_openai_server()
    print("ALL hex-llm v2 E2E PACKER, CDSP & OPENAI SERVER TESTS PASSED!")
    sys.exit(0)
