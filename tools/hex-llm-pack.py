#!/usr/bin/env python3
"""
hex-llm-pack.py — Pure-Python + NumPy Weight & Tokenizer Packer for hex-llm v2 (.hllm)

Converts real models directly into Hexagon v73 HVX 128B-coalesced .hllm v2 binaries:
  1. HuggingFace BitNet b1.58-2B-4T safetensors directory (config.json + model.safetensors + tokenizer.json)
     - Native 1.58-bit ternary weights unpacked losslessly and repacked into HVX vlut16 [N/128, K/4, 128]
     - Tied token_embd/lm_head packed into HVX Q8_0 vrmpy [V/32, K/4, 128] + fp32 row scales
  2. GGUF v2/v3 models (*.gguf):
     - Native BitNet I2_S (ggml-model-i2_s.gguf) & TQ2_0 ternary weights
     - Any Llama / Qwen2 / Qwen3 GGUF (F32, F16, BF16, Q8_0, Q4_0, Q4_K) quantized per-row to
       1.58-bit ternary {-1, 0, +1} or 2-bit {-1, 0, +1, +2} for HVX vlut16
  3. Built-in BPE tokenizer serializer (embeds vocab, scores, flags & integer merge table directly in .hllm)

Zero PyTorch / transformers / QAIRT dependency — only Python 3 + NumPy!
"""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path
from typing import BinaryIO, Dict, List, Optional, Tuple

import numpy as np

# Must match include/hexrt/llm_abi.h and include/hexrt/hllm_format.h
HLLM_MAGIC = b"HLLM0002"
HLLM_VERSION = 2

ARCH_BITNET = 0
ARCH_LLAMA = 1
ARCH_QWEN2 = 2
ARCH_QWEN3 = 3

DTYPE_F32 = 0
DTYPE_F16 = 1
DTYPE_Q8_HVX32 = 2
DTYPE_W2_HVX128 = 3
DTYPE_Q4_0_HVX128 = 4

TOK_NONE = 0
TOK_BYTE_BPE = 1
TOK_SPM_BPE = 2

FLAG_HAS_SUB_NORM = 1 << 0
FLAG_ACT_RELU2 = 1 << 1
FLAG_ROPE_NEOX = 1 << 2
FLAG_HAS_QKV_BIAS = 1 << 3
FLAG_HAS_QK_NORM = 1 << 4
FLAG_TIED_EMBD = 1 << 5
FLAG_EMBD_F16 = 1 << 6
FLAG_WEIGHTS_Q4_0 = 1 << 7

# HVX vlut16 code mapping: code 0 -> 0, code 1 -> +1, code 2 -> -1, code 3 -> +2
# LUT from ternary {-1, 0, +1} shifted by +1 -> {0, 1, 2} to HVX codes {2, 0, 1}
TERNARY_TO_HVX = np.array([2, 0, 1], dtype=np.uint8)  # index 0=-1 -> 2, index 1=0 -> 0, index 2=+1 -> 1


def align_up(n: int, a: int) -> int:
    return (n + a - 1) & ~(a - 1)


def bf16_to_f32(raw_u16: np.ndarray) -> np.ndarray:
    u32 = raw_u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def pack_w2_hvx128(codes_u8: np.ndarray) -> bytes:
    """Pack [N, K] uint8 codes in {0,1,2,3} into HVX 128B vlut16 layout [N/128, K/4, 128]."""
    N, K = codes_u8.shape
    N_pad = align_up(N, 128)
    K_pad = align_up(K, 128)
    if N_pad != N or K_pad != K:
        padded = np.zeros((N_pad, K_pad), dtype=np.uint8)
        padded[:N, :K] = codes_u8
        codes_u8 = padded
        N, K = N_pad, K_pad
    c = codes_u8.reshape(N // 128, 128, K // 4, 4).transpose(0, 2, 1, 3)
    packed = (c[..., 0] | (c[..., 1] << 2) | (c[..., 2] << 4) | (c[..., 3] << 6)).astype(np.uint8)
    return np.ascontiguousarray(packed).tobytes()


def quantize_f32_to_w2_hvx128(W: np.ndarray, mode: str = "ternary") -> Tuple[bytes, np.ndarray]:
    """Per-row AbsMean 1.58-bit ternary (or 2-bit {-1,0,+1,+2}) quantization + HVX packing."""
    W = np.asarray(W, dtype=np.float32)
    N, K = W.shape
    N_pad = align_up(N, 128)
    K_pad = align_up(K, 128)
    scales = np.zeros(N_pad, dtype=np.float32)

    if mode == "2bit":
        # Per-row absmean scaled to {-1, 0, +1, +2} (4 levels, asymmetric positive range)
        gamma = np.maximum(np.mean(np.abs(W), axis=1), 1e-8).astype(np.float32)
        q = np.clip(np.rint(W / gamma[:, None]), -1, 2).astype(np.int8)
        # Map -1->2, 0->0, +1->1, +2->3
        lut = np.array([2, 0, 1, 3], dtype=np.uint8)
        codes = lut[(q + 1).astype(np.int32)]
        scales[:N] = gamma
    else:
        # Pure 1.58-bit BitNet AbsMean ternary {-1, 0, +1}
        gamma = np.maximum(np.mean(np.abs(W), axis=1), 1e-8).astype(np.float32)
        q = np.clip(np.rint(W / gamma[:, None]), -1, 1).astype(np.int8)
        codes = TERNARY_TO_HVX[(q + 1).astype(np.int32)]
        scales[:N] = gamma

    return pack_w2_hvx128(codes), scales


def pack_q4_0_hvx128(u_nibbles: np.ndarray, block_scales: np.ndarray) -> bytes:
    """Pack block-32 Q4_0 weights u in [0..15] (shape [N, K]) and fp32 scales (shape [N, K//32])
    into HLLM_DTYPE_Q4_0_HVX128 layout:
      [N_pad/128, K_pad/32, 2560B] where each 2560B tile has:
        - 2048B weights: 4 sub-blocks (32 rows) x 4 vecs (8 K-cols: lo=0..3, hi=4..7) x 128B (r*4+c)
        - 512B scales:   128 float32 block scales for rows nb*128..+127.
    """
    N, K = u_nibbles.shape
    N_pad = align_up(N, 128)
    K_pad = align_up(K, 128)
    if N_pad != N or K_pad != K:
        u_pad = np.full((N_pad, K_pad), 8, dtype=np.uint8)  # 8 -> signed 0
        u_pad[:N, :K] = u_nibbles
        s_pad = np.zeros((N_pad, K_pad // 32), dtype=np.float32)
        s_pad[:N, : K // 32] = block_scales
        u_nibbles, block_scales = u_pad, s_pad
        N, K = N_pad, K_pad

    n_nb = N // 128
    n_kt = K // 32
    u = u_nibbles.reshape(n_nb, 4, 32, n_kt, 4, 2, 4)
    lo = u[:, :, :, :, :, 0, :]
    hi = u[:, :, :, :, :, 1, :]
    lo_t = lo.transpose(0, 3, 1, 4, 2, 5)
    hi_t = hi.transpose(0, 3, 1, 4, 2, 5)
    w_packed = ((lo_t & 0x0F) | ((hi_t & 0x0F) << 4)).astype(np.uint8).reshape(n_nb, n_kt, 2048)

    s_t = np.ascontiguousarray(block_scales.reshape(n_nb, 128, n_kt).transpose(0, 2, 1), dtype="<f4")
    s_bytes = s_t.view(np.uint8).reshape(n_nb, n_kt, 512)

    tiles = np.concatenate([w_packed, s_bytes], axis=2)  # (n_nb, n_kt, 2560)
    return np.ascontiguousarray(tiles).tobytes()


def quantize_f32_to_q4_0_hvx128(W: np.ndarray) -> bytes:
    """Quantize float32 [N, K] into native block-32 Q4_0 and pack to HLLM_DTYPE_Q4_0_HVX128."""
    W = np.asarray(W, dtype=np.float32)
    N, K = W.shape
    N_pad = align_up(N, 128)
    K_pad = align_up(K, 128)
    if N_pad != N or K_pad != K:
        Wp = np.zeros((N_pad, K_pad), dtype=np.float32)
        Wp[:N, :K] = W
        W = Wp
        N, K = N_pad, K_pad
    blocks = W.reshape(N, K // 32, 32)
    amax = np.max(np.abs(blocks), axis=2)
    scales = (amax / 7.0).astype(np.float32)
    inv = np.where(amax > 1e-10, 7.0 / np.maximum(amax, 1e-10), 0.0).astype(np.float32)
    q = np.clip(np.rint(blocks * inv[:, :, None]), -8, 7).astype(np.int16)
    u = (q + 8).astype(np.uint8).reshape(N, K)
    return pack_q4_0_hvx128(u, scales)


def pack_q8_hvx32_chunked(
    row_iter,
    N: int,
    K: int,
    N_pad: int,
    K_pad: int,
) -> Tuple[bytearray, np.ndarray]:
    """Pack [N, K] float32 rows (yielded as (start_row, float32_chunk)) into HVX Q8_0 [N_pad/32, K_pad/4, 128]."""
    out_q = bytearray(N_pad * K_pad)
    scales = np.zeros(N_pad, dtype=np.float32)
    out_mv = memoryview(out_q)

    # Buffer rows in multiples of 32
    buf_rows: List[np.ndarray] = []
    buf_count = 0
    written_blocks = 0

    def flush_block(rows32: np.ndarray):
        nonlocal written_blocks
        nb_local = rows32.shape[0] // 32
        row_max = np.maximum(np.max(np.abs(rows32), axis=1), 1e-8)
        sc = (row_max / 127.0).astype(np.float32)
        q = np.clip(np.rint(rows32 / sc[:, None]), -127, 127).astype(np.int8)
        if K_pad != K:
            qp = np.zeros((rows32.shape[0], K_pad), dtype=np.int8)
            qp[:, :K] = q
            q = qp
        packed = np.ascontiguousarray(q.reshape(nb_local, 32, K_pad // 4, 4).transpose(0, 2, 1, 3))
        b_start = written_blocks * 32 * K_pad
        b_len = packed.nbytes
        out_mv[b_start : b_start + b_len] = packed.tobytes()
        scales[written_blocks * 32 : (written_blocks + nb_local) * 32] = sc
        written_blocks += nb_local

    for chunk in row_iter:
        buf_rows.append(chunk)
        buf_count += chunk.shape[0]
        if buf_count >= 1024:
            mat = np.concatenate(buf_rows, axis=0)
            usable = (mat.shape[0] // 32) * 32
            if usable > 0:
                flush_block(mat[:usable])
            rem = mat[usable:]
            buf_rows = [rem] if rem.shape[0] > 0 else []
            buf_count = rem.shape[0]

    if buf_count > 0:
        mat = np.concatenate(buf_rows, axis=0)
        rem_pad = align_up(mat.shape[0], 32)
        if rem_pad != mat.shape[0]:
            z = np.zeros((rem_pad, K), dtype=np.float32)
            z[: mat.shape[0]] = mat
            mat = z
        flush_block(mat)

    return out_q, scales


# =============================================================================
# Tokenizer Serializer (matches hllm_tok_header_t / hllm_tok_entry_t / hllm_tok_merge_t)
# =============================================================================

def serialize_tokenizer_blob(
    vocab_tokens: List[Tuple[bytes, float, int]],  # (raw_utf8_bytes, score, flags)
    merges: List[Tuple[int, int, int]],            # (left_id, right_id, merged_id)
    tok_flags: int = 0,
) -> bytes:
    parts = [struct.pack("<IIII", len(vocab_tokens), len(merges), tok_flags, 0)]
    for raw, score, flags in vocab_tokens:
        if len(raw) > 65535:
            raw = raw[:65535]
        parts.append(struct.pack("<HBBf", len(raw), flags & 0xFF, 0, float(score)))
        parts.append(raw)
    if merges:
        arr = np.asarray(merges, dtype="<i4")
        parts.append(arr.tobytes())
    return b"".join(parts)


def parse_hf_tokenizer_json(tok_path: Path, vocab_size_hint: int) -> Tuple[bytes, int, int, int, int]:
    """Parse HuggingFace tokenizer.json into compact .hllm binary tokenizer blob."""
    with open(tok_path, "r", encoding="utf-8") as f:
        tj = json.load(f)

    model = tj.get("model", {})
    vocab_map: Dict[str, int] = model.get("vocab", {})
    added_tokens = tj.get("added_tokens", [])

    max_id = max([vocab_size_hint - 1] + list(vocab_map.values()) + [t["id"] for t in added_tokens])
    n_vocab = max_id + 1

    id_to_str: List[Optional[str]] = [None] * n_vocab
    id_flags: List[int] = [0] * n_vocab

    for tok_s, tid in vocab_map.items():
        if 0 <= tid < n_vocab:
            id_to_str[tid] = tok_s

    bos_id, eos_id, eot_id, pad_id = -1, -1, -1, -1
    str_to_id: Dict[str, int] = dict(vocab_map)

    for at in added_tokens:
        tid = int(at["id"])
        content = at["content"]
        if 0 <= tid < n_vocab:
            id_to_str[tid] = content
            if at.get("special", False):
                id_flags[tid] |= 1
            str_to_id[content] = tid
        if content in ("<|begin_of_text|>", "<s>"):
            bos_id = tid
        elif content in ("<|end_of_text|>", "</s>"):
            eos_id = tid
        elif content in ("<|eot_id|>", "<|im_end|>"):
            eot_id = tid
        elif content in ("<|pad|>", "<pad>", "<|finetune_right_pad_id|>"):
            pad_id = tid

    # Parse BPE merges -> integer triples (left_id, right_id, merged_id)
    raw_merges = model.get("merges", [])
    merges: List[Tuple[int, int, int]] = []
    for m in raw_merges:
        if isinstance(m, str):
            sp = m.split(" ")
            if len(sp) != 2:
                continue
            a, b = sp[0], sp[1]
        elif isinstance(m, list) and len(m) == 2:
            a, b = m[0], m[1]
        else:
            continue
        la = str_to_id.get(a)
        rb = str_to_id.get(b)
        ab = str_to_id.get(a + b)
        if la is not None and rb is not None and ab is not None:
            merges.append((la, rb, ab))

    vocab_entries: List[Tuple[bytes, float, int]] = []
    for tid in range(n_vocab):
        s = id_to_str[tid]
        raw = s.encode("utf-8") if s is not None else b""
        vocab_entries.append((raw, 0.0, id_flags[tid]))

    blob = serialize_tokenizer_blob(vocab_entries, merges, tok_flags=0)
    return blob, bos_id, eos_id, eot_id, pad_id


# =============================================================================
# .hllm v2 File Writer
# =============================================================================

class HllmWriter:
    def __init__(self, out_path: Path):
        self.out_path = out_path
        self.tensors: List[Tuple[str, int, int, int, bytes]] = []  # (name, dtype, dim0, dim1, raw_bytes)

    def add_tensor(self, name: str, dtype: int, dim0: int, dim1: int, data: bytes | bytearray | np.ndarray):
        if isinstance(data, np.ndarray):
            raw = np.ascontiguousarray(data).tobytes()
        elif isinstance(data, bytearray):
            raw = bytes(data)
        else:
            raw = data
        self.tensors.append((name, dtype, dim0, dim1, raw))

    def write(
        self,
        arch: int,
        vocab_size: int,
        vocab_padded: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int,
        head_dim: int,
        d_ff: int,
        max_seq: int,
        flags: int,
        rope_theta: float,
        rms_norm_eps: float,
        bos_id: int,
        eos_id: int,
        eot_id: int,
        pad_id: int,
        tok_type: int,
        tok_blob: bytes,
        model_name: str,
        chat_template: str,
    ):
        header_sz = 256
        tok_offset = align_up(header_sz, 64)
        tok_bytes = len(tok_blob)
        table_offset = align_up(tok_offset + tok_bytes, 64)
        table_bytes = len(self.tensors) * 64
        data_offset = align_up(table_offset + table_bytes, 4096)

        entries_bin = bytearray()
        cur_off = 0
        offsets: List[int] = []
        for name, dtype, dim0, dim1, raw in self.tensors:
            cur_off = align_up(cur_off, 128)
            offsets.append(cur_off)
            name_b = name.encode("utf-8")[:31].ljust(32, b"\x00")
            entries_bin += struct.pack("<32sIIIIQQ", name_b, dtype, 0, dim0, dim1, cur_off, len(raw))
            cur_off += len(raw)

        data_bytes = align_up(cur_off, 128)
        mname_b = model_name.encode("utf-8")[:63].ljust(64, b"\x00")
        ctmpl_b = chat_template.encode("utf-8")[:31].ljust(32, b"\x00")

        hdr = struct.pack(
            "<8sII"          # magic, version, arch (16)
            "IIIIIIII"       # vocab_size..d_ff (32 -> 48)
            "IIff"           # max_seq, flags, rope_theta, rms_norm_eps (16 -> 64)
            "iiii"           # bos, eos, eot, pad (16 -> 80)
            "II"             # tok_type, num_tensors (8 -> 88)
            "QQQQQ"          # tok_offset, tok_bytes, table_offset, data_offset, data_bytes (40 -> 128)
            "64s32s32s",     # model_name, chat_template, reserved (128 -> 256)
            HLLM_MAGIC, HLLM_VERSION, arch,
            vocab_size, vocab_padded, d_model, n_layers, n_heads, n_kv_heads, head_dim, d_ff,
            max_seq, flags, float(rope_theta), float(rms_norm_eps),
            bos_id, eos_id, eot_id, pad_id,
            tok_type, len(self.tensors),
            tok_offset, tok_bytes, table_offset, data_offset, data_bytes,
            mname_b, ctmpl_b, b"\x00" * 32,
        )
        assert len(hdr) == 256, f"Header size mismatch: {len(hdr)}"

        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.out_path, "wb") as f:
            f.write(hdr)
            f.write(b"\x00" * (tok_offset - f.tell()))
            f.write(tok_blob)
            f.write(b"\x00" * (table_offset - f.tell()))
            f.write(entries_bin)
            f.write(b"\x00" * (data_offset - f.tell()))
            for idx, (_, _, _, _, raw) in enumerate(self.tensors):
                want = data_offset + offsets[idx]
                cur = f.tell()
                if want > cur:
                    f.write(b"\x00" * (want - cur))
                f.write(raw)
            end_want = data_offset + data_bytes
            if end_want > f.tell():
                f.write(b"\x00" * (end_want - f.tell()))

        total_mb = self.out_path.stat().st_size / (1024 * 1024)
        print(f"[hex-llm-pack] Wrote {self.out_path} ({total_mb:.2f} MiB, {len(self.tensors)} tensors)")


# =============================================================================
# Source 1: HuggingFace BitNet Safetensors Directory (microsoft/bitnet-b1.58-2B-4T)
# =============================================================================

class SafetensorsReader:
    def __init__(self, model_dir: Path):
        self.files: Dict[str, Tuple[Path, dict, int]] = {}
        index_file = model_dir / "model.safetensors.index.json"
        if index_file.exists():
            with open(index_file, "r", encoding="utf-8") as f:
                wmap = json.load(f)["weight_map"]
            unique_files = sorted(set(wmap.values()))
            for fname in unique_files:
                self._index_file(model_dir / fname)
        else:
            st_file = model_dir / "model.safetensors"
            if not st_file.exists():
                raise FileNotFoundError(f"No model.safetensors found in {model_dir}")
            self._index_file(st_file)

    def _index_file(self, path: Path):
        with open(path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len).decode("utf-8"))
        data_start = 8 + hdr_len
        for k, meta in hdr.items():
            if k == "__metadata__":
                continue
            self.files[k] = (path, meta, data_start)

    def has(self, key: str) -> bool:
        return key in self.files

    def read_raw(self, key: str) -> Tuple[str, List[int], bytes]:
        path, meta, data_start = self.files[key]
        off0, off1 = meta["data_offsets"]
        with open(path, "rb") as f:
            f.seek(data_start + off0)
            raw = f.read(off1 - off0)
        return meta["dtype"], meta["shape"], raw

    def read_f32(self, key: str) -> np.ndarray:
        dtype, shape, raw = self.read_raw(key)
        if dtype == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        elif dtype == "BF16":
            u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
            return bf16_to_f32(u16)
        elif dtype == "F16":
            return np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
        else:
            raise ValueError(f"Unsupported float dtype {dtype} for {key}")

    def read_u8(self, key: str) -> np.ndarray:
        dtype, shape, raw = self.read_raw(key)
        if dtype != "U8":
            raise ValueError(f"Expected U8 for {key}, got {dtype}")
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()


def unpack_hf_bitnet_u8(packed_u8: np.ndarray) -> np.ndarray:
    """
    Exact inverse of HuggingFace transformers BitNet unpack_weights():
      packed_u8 has shape (N//4, K), dtype uint8.
      Quadrant i in 0..3 occupies rows [i*(N//4) .. (i+1)*(N//4) - 1], bits [(2i+1):(2i)].
      Stored codes {0, 1, 2} represent ternary {-1, 0, +1}.
      Returns HVX vlut16 codes (N, K) uint8 where 0->0, 1->+1, 2->-1!
    """
    n4, K = packed_u8.shape
    N = n4 * 4
    codes = np.empty((N, K), dtype=np.uint8)
    for i in range(4):
        raw2 = (packed_u8 >> (2 * i)) & 3
        # Clamp safety: raw2 in {0, 1, 2} -> ternary {-1, 0, +1} -> HVX {2, 0, 1}
        raw2 = np.minimum(raw2, 2)
        codes[i * n4 : (i + 1) * n4] = TERNARY_TO_HVX[raw2]
    return codes


def pack_hf_bitnet(model_dir: Path, out_path: Path, max_seq_override: Optional[int], scale_mode: str):
    t0 = time.time()
    with open(model_dir / "config.json", "r", encoding="utf-8") as f:
        cfg = json.load(f)

    vocab_size = int(cfg["vocab_size"])
    d_model = int(cfg["hidden_size"])
    n_layers = int(cfg["num_hidden_layers"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv_heads = int(cfg.get("num_key_value_heads", n_heads))
    head_dim = int(cfg.get("head_dim", d_model // n_heads))
    d_ff = int(cfg["intermediate_size"])
    max_seq = int(max_seq_override or cfg.get("max_position_embeddings", 4096))
    rope_theta = float(cfg.get("rope_theta", 500000.0))
    rms_eps = float(cfg.get("rms_norm_eps", 1e-5))
    tie_embd = bool(cfg.get("tie_word_embeddings", True))
    hidden_act = str(cfg.get("hidden_act", "relu2")).lower()

    vocab_padded = align_up(vocab_size, 128)
    d_model_pad = align_up(d_model, 128)
    d_ff_pad = align_up(d_ff, 128)

    flags = FLAG_ROPE_NEOX
    if "relu2" in hidden_act or "relu_sqr" in hidden_act:
        flags |= FLAG_ACT_RELU2
    if tie_embd:
        flags |= FLAG_TIED_EMBD

    reader = SafetensorsReader(model_dir)
    if reader.has("model.layers.0.self_attn.attn_sub_norm.weight") or reader.has("model.layers.0.attn_sub_norm.weight"):
        flags |= FLAG_HAS_SUB_NORM

    # Parse tokenizer.json
    tok_path = model_dir / "tokenizer.json"
    if tok_path.exists():
        tok_blob, bos_id, eos_id, eot_id, pad_id = parse_hf_tokenizer_json(tok_path, vocab_size)
        tok_type = TOK_BYTE_BPE
    else:
        tok_blob = b""
        tok_type = TOK_NONE
        bos_id = int(cfg.get("bos_token_id", 128000))
        eos_id = int(cfg.get("eos_token_id", 128001))
        eot_id = 128009
        pad_id = -1

    if bos_id < 0 and "bos_token_id" in cfg and cfg["bos_token_id"] is not None:
        bos_id = int(cfg["bos_token_id"])
    if eos_id < 0 and "eos_token_id" in cfg and cfg["eos_token_id"] is not None:
        ev = cfg["eos_token_id"]
        eos_id = int(ev[0] if isinstance(ev, list) else ev)

    print(
        f"[hex-llm-pack] HF BitNet: layers={n_layers}, d={d_model}, ff={d_ff}, "
        f"heads={n_heads}/{n_kv_heads}, hd={head_dim}, vocab={vocab_size}, act={hidden_act}, "
        f"subln={bool(flags & FLAG_HAS_SUB_NORM)}, tied={tie_embd}"
    )

    writer = HllmWriter(out_path)

    # 1. Token embeddings (+ tied lm_head) -> HVX Q8_0 coalesced
    print("[hex-llm-pack] Packing tok_embd -> HVX Q8_0 coalesced...")
    emb_path, emb_meta, emb_data_start = reader.files["model.embed_tokens.weight"]
    emb_dtype = emb_meta["dtype"]
    emb_off0 = emb_meta["data_offsets"][0]
    row_bytes = d_model * (2 if emb_dtype in ("BF16", "F16") else 4)

    def emb_row_iter():
        chunk_rows = 4096
        with open(emb_path, "rb") as ef:
            ef.seek(emb_data_start + emb_off0)
            for start in range(0, vocab_size, chunk_rows):
                n = min(chunk_rows, vocab_size - start)
                raw = ef.read(n * row_bytes)
                if emb_dtype == "BF16":
                    yield bf16_to_f32(np.frombuffer(raw, dtype="<u2").reshape(n, d_model))
                elif emb_dtype == "F16":
                    yield np.frombuffer(raw, dtype="<f2").reshape(n, d_model).astype(np.float32)
                else:
                    yield np.frombuffer(raw, dtype="<f4").reshape(n, d_model).copy()

    emb_q8, emb_sc = pack_q8_hvx32_chunked(emb_row_iter(), vocab_size, d_model, vocab_padded, d_model_pad)
    writer.add_tensor("tok_embd", DTYPE_Q8_HVX32, vocab_padded, d_model_pad, emb_q8)
    writer.add_tensor("tok_embd_s", DTYPE_F32, vocab_padded, 1, emb_sc)
    del emb_q8, emb_sc

    if not tie_embd and reader.has("lm_head.weight"):
        print("[hex-llm-pack] Packing separate lm_head -> HVX Q8_0 coalesced...")
        lm_w = reader.read_f32("lm_head.weight")
        lm_q8, lm_sc = pack_q8_hvx32_chunked([lm_w], vocab_size, d_model, vocab_padded, d_model_pad)
        writer.add_tensor("lm_head", DTYPE_Q8_HVX32, vocab_padded, d_model_pad, lm_q8)
        writer.add_tensor("lm_head_s", DTYPE_F32, vocab_padded, 1, lm_sc)
        del lm_w, lm_q8, lm_sc

    out_norm = np.zeros(d_model_pad, dtype=np.float32)
    out_norm[:d_model] = reader.read_f32("model.norm.weight")
    writer.add_tensor("output_norm", DTYPE_F32, d_model_pad, 1, out_norm)

    # HuggingFace BitNet AutoBitLinear stores weight_scale as direct multiplier (* weight_scale).
    sample_scale_key = "model.layers.0.self_attn.q_proj.weight_scale"
    invert_scale = (scale_mode == "invert")
    if reader.has(sample_scale_key):
        sv0 = float(reader.read_f32(sample_scale_key).reshape(-1)[0])
        print(
            f"[hex-llm-pack] Sample q_proj.weight_scale={sv0:.6f} -> "
            f"{'INVERTING (1.0 / scale)' if invert_scale else 'DIRECT (* scale)'}"
        )

    def pack_bitlinear(hf_prefix: str, out_w_name: str, out_s_name: str, expect_N: int, expect_K: int):
        w_key = f"{hf_prefix}.weight"
        s_key = f"{hf_prefix}.weight_scale"
        dtype, shape, _ = reader.read_raw(w_key)
        N_pad = align_up(expect_N, 128)
        if dtype == "U8":
            u8 = reader.read_u8(w_key)
            codes = unpack_hf_bitnet_u8(u8)
            assert codes.shape == (expect_N, expect_K), f"{w_key}: got {codes.shape}, expected {(expect_N, expect_K)}"
            packed = pack_w2_hvx128(codes)
            sc_raw = float(reader.read_f32(s_key).reshape(-1)[0])
            sc_val = (1.0 / sc_raw) if invert_scale else sc_raw
            scales = np.full(N_pad, sc_val, dtype=np.float32)
            if N_pad != expect_N:
                scales[expect_N:] = 0.0
        else:
            # BF16/F16/F32 unpacked BitNet checkpoint (e.g. bitnet-b1.58-2B-4T-bf16)
            W = reader.read_f32(w_key)
            packed, scales = quantize_f32_to_w2_hvx128(W, mode="ternary")
        writer.add_tensor(out_w_name, DTYPE_W2_HVX128, N_pad, align_up(expect_K, 128), packed)
        writer.add_tensor(out_s_name, DTYPE_F32, N_pad, 1, scales)

    def pad_f32(arr: np.ndarray, target: int) -> np.ndarray:
        if arr.size == target:
            return arr.astype(np.float32)
        out = np.zeros(target, dtype=np.float32)
        out[: arr.size] = arr
        return out

    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    for il in range(n_layers):
        p = f"model.layers.{il}"
        writer.add_tensor(f"L{il}.attn_norm", DTYPE_F32, d_model_pad, 1, pad_f32(reader.read_f32(f"{p}.input_layernorm.weight"), d_model_pad))
        writer.add_tensor(f"L{il}.ffn_norm", DTYPE_F32, d_model_pad, 1, pad_f32(reader.read_f32(f"{p}.post_attention_layernorm.weight"), d_model_pad))

        for kcand in (f"{p}.self_attn.attn_sub_norm.weight", f"{p}.attn_sub_norm.weight"):
            if reader.has(kcand):
                writer.add_tensor(f"L{il}.attn_sub_norm", DTYPE_F32, align_up(q_dim, 128), 1, pad_f32(reader.read_f32(kcand), align_up(q_dim, 128)))
                break
        for kcand in (f"{p}.mlp.ffn_sub_norm.weight", f"{p}.ffn_sub_norm.weight", f"{p}.mlp.ffn_layernorm.weight"):
            if reader.has(kcand):
                writer.add_tensor(f"L{il}.ffn_sub_norm", DTYPE_F32, d_ff_pad, 1, pad_f32(reader.read_f32(kcand), d_ff_pad))
                break

        pack_bitlinear(f"{p}.self_attn.q_proj", f"L{il}.wq", f"L{il}.sq", q_dim, d_model)
        pack_bitlinear(f"{p}.self_attn.k_proj", f"L{il}.wk", f"L{il}.sk", kv_dim, d_model)
        pack_bitlinear(f"{p}.self_attn.v_proj", f"L{il}.wv", f"L{il}.sv", kv_dim, d_model)
        pack_bitlinear(f"{p}.self_attn.o_proj", f"L{il}.wo", f"L{il}.so", d_model, q_dim)
        pack_bitlinear(f"{p}.mlp.gate_proj", f"L{il}.wgate", f"L{il}.sgate", d_ff, d_model)
        pack_bitlinear(f"{p}.mlp.up_proj", f"L{il}.wup", f"L{il}.sup", d_ff, d_model)
        pack_bitlinear(f"{p}.mlp.down_proj", f"L{il}.wdown", f"L{il}.sdown", d_model, d_ff)

        if (il + 1) % 5 == 0 or il + 1 == n_layers:
            print(f"[hex-llm-pack] Packed layer {il + 1}/{n_layers} ({time.time() - t0:.1f}s)")

    writer.write(
        arch=ARCH_BITNET,
        vocab_size=vocab_size,
        vocab_padded=vocab_padded,
        d_model=d_model_pad,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        d_ff=d_ff_pad,
        max_seq=max_seq,
        flags=flags,
        rope_theta=rope_theta,
        rms_norm_eps=rms_eps,
        bos_id=bos_id,
        eos_id=eos_id,
        eot_id=eot_id,
        pad_id=pad_id,
        tok_type=tok_type,
        tok_blob=tok_blob,
        model_name=model_dir.name,
        chat_template="llama3",
    )


# =============================================================================
# Source 2: Pure-Python GGUF v2/v3 Reader (BitNet I2_S, TQ2_0, F16, BF16, Q8_0, Q4_0, Q4_K)
# =============================================================================

GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

GGML_F32 = 0
GGML_F16 = 1
GGML_Q4_0 = 2
GGML_Q4_1 = 3
GGML_Q5_0 = 6
GGML_Q8_0 = 8
GGML_Q4_K = 12
GGML_Q6_K = 14
GGML_BF16 = 30
GGML_TQ1_0 = 34
GGML_TQ2_0 = 35
GGML_I2_S = 36


class GGUFReader:
    def __init__(self, path: Path):
        self.path = path
        self.kv: Dict[str, object] = {}
        self.tensors: Dict[str, Tuple[List[int], int, int]] = {}  # name -> (dims, ggml_type, rel_offset)
        self.data_offset = 0
        self._parse()

    @staticmethod
    def _read_str(f: BinaryIO) -> str:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", errors="replace")

    @classmethod
    def _read_val(cls, f: BinaryIO, vtype: int):
        fmts = {
            GGUF_TYPE_UINT8: "<B", GGUF_TYPE_INT8: "<b",
            GGUF_TYPE_UINT16: "<H", GGUF_TYPE_INT16: "<h",
            GGUF_TYPE_UINT32: "<I", GGUF_TYPE_INT32: "<i",
            GGUF_TYPE_FLOAT32: "<f", GGUF_TYPE_BOOL: "<?",
            GGUF_TYPE_UINT64: "<Q", GGUF_TYPE_INT64: "<q",
            GGUF_TYPE_FLOAT64: "<d",
        }
        if vtype in fmts:
            fmt = fmts[vtype]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
        if vtype == GGUF_TYPE_STRING:
            return cls._read_str(f)
        if vtype == GGUF_TYPE_ARRAY:
            et = struct.unpack("<I", f.read(4))[0]
            cnt = struct.unpack("<Q", f.read(8))[0]
            if et in fmts:
                fmt = fmts[et]
                sz = struct.calcsize(fmt)
                raw = f.read(sz * cnt)
                return list(struct.unpack("<" + fmt[1] * cnt, raw))
            return [cls._read_val(f, et) for _ in range(cnt)]
        raise ValueError(f"Unknown GGUF value type {vtype}")

    def _parse(self):
        with open(self.path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {magic!r}")
            version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            if version not in (2, 3):
                raise ValueError(f"Unsupported GGUF version {version}")
            for _ in range(n_kv):
                k = self._read_str(f)
                vt = struct.unpack("<I", f.read(4))[0]
                self.kv[k] = self._read_val(f, vt)
            for _ in range(n_tensors):
                name = self._read_str(f)
                ndims = struct.unpack("<I", f.read(4))[0]
                dims = list(struct.unpack("<" + "Q" * ndims, f.read(8 * ndims)))
                gtype, off = struct.unpack("<IQ", f.read(12))
                self.tensors[name] = (dims, gtype, off)
            alignment = int(self.kv.get("general.alignment", 32))
            self.data_offset = align_up(f.tell(), alignment)

    def has(self, name: str) -> bool:
        return name in self.tensors

    def read_tensor_bytes(self, name: str, nbytes: int) -> bytes:
        _, _, rel_off = self.tensors[name]
        with open(self.path, "rb") as f:
            f.seek(self.data_offset + rel_off)
            return f.read(nbytes)

    def read_f32(self, name: str) -> np.ndarray:
        dims, gtype, _ = self.tensors[name]
        # GGUF dims are [ne0, ne1, ...] where ne0 is fastest (K) and ne1 is rows (N)!
        shape = tuple(reversed(dims))
        numel = int(np.prod(shape))
        if gtype == GGML_F32:
            return np.frombuffer(self.read_tensor_bytes(name, numel * 4), dtype="<f4").reshape(shape).copy()
        if gtype == GGML_F16:
            return np.frombuffer(self.read_tensor_bytes(name, numel * 2), dtype="<f2").reshape(shape).astype(np.float32)
        if gtype == GGML_BF16:
            return bf16_to_f32(np.frombuffer(self.read_tensor_bytes(name, numel * 2), dtype="<u2").reshape(shape))
        if gtype == GGML_Q8_0:
            nblk = numel // 32
            raw = np.frombuffer(self.read_tensor_bytes(name, nblk * 34), dtype=np.uint8).reshape(nblk, 34)
            d = raw[:, :2].copy().view("<f2").astype(np.float32)
            qs = raw[:, 2:].view(np.int8).astype(np.float32)
            return (qs * d).reshape(shape)
        if gtype == GGML_Q4_0:
            nblk = numel // 32
            raw = np.frombuffer(self.read_tensor_bytes(name, nblk * 18), dtype=np.uint8).reshape(nblk, 18)
            d = raw[:, :2].copy().view("<f2").astype(np.float32)
            qs = raw[:, 2:]
            lo = (qs & 0x0F).astype(np.float32) - 8.0
            hi = (qs >> 4).astype(np.float32) - 8.0
            out = np.concatenate([lo, hi], axis=1) * d
            return out.reshape(shape)
        if gtype == GGML_Q4_1:
            nblk = numel // 32
            raw = np.frombuffer(self.read_tensor_bytes(name, nblk * 20), dtype=np.uint8).reshape(nblk, 20)
            d = raw[:, 0:2].copy().view("<f2").astype(np.float32)
            m = raw[:, 2:4].copy().view("<f2").astype(np.float32)
            qs = raw[:, 4:]
            lo = (qs & 0x0F).astype(np.float32)
            hi = (qs >> 4).astype(np.float32)
            out = np.concatenate([lo, hi], axis=1) * d + m
            return out.reshape(shape)
        if gtype == GGML_Q5_0:
            nblk = numel // 32
            raw = np.frombuffer(self.read_tensor_bytes(name, nblk * 22), dtype=np.uint8).reshape(nblk, 22)
            d = raw[:, 0:2].copy().view("<f2").astype(np.float32)
            qh = raw[:, 2:6].copy().view("<u4")
            qs = raw[:, 6:]
            bits_lo = ((qh >> np.arange(16, dtype=np.uint32)[None, :]) & 1).astype(np.int16) << 4
            bits_hi = ((qh >> np.arange(16, 32, dtype=np.uint32)[None, :]) & 1).astype(np.int16) << 4
            lo = ((qs & 0x0F).astype(np.int16) | bits_lo).astype(np.float32) - 16.0
            hi = ((qs >> 4).astype(np.int16) | bits_hi).astype(np.float32) - 16.0
            out = np.concatenate([lo, hi], axis=1) * d
            return out.reshape(shape)
        if gtype == GGML_Q4_K:
            return dequant_q4_k(self.read_tensor_bytes(name, (numel // 256) * 144), shape)
        if gtype == GGML_Q6_K:
            return dequant_q6_k(self.read_tensor_bytes(name, (numel // 256) * 210), shape)
        raise ValueError(f"Unsupported GGUF float dequant type {gtype} for {name}")

    def read_i2_s_to_hvx(self, name: str) -> Tuple[bytes, np.ndarray]:
        """Unpack BitNet GGML_TYPE_I2_S tensor (128-element 4-stride blocks + trailing f32 scale)."""
        dims, gtype, _ = self.tensors[name]
        assert gtype == GGML_I2_S
        K, N = int(dims[0]), int(dims[1])
        numel = N * K
        payload_bytes = numel // 4
        raw = self.read_tensor_bytes(name, payload_bytes + 32)
        scale = struct.unpack("<f", raw[payload_bytes : payload_bytes + 4])[0]

        # I2_S 128-element block layout (32 bytes per block):
        # byte[gp] packs elements (gp, gp+32, gp+64, gp+96) in bits [7:6], [5:4], [3:2], [1:0]
        # with I2_S ternary code 0=-1, 1=0, 2=+1!
        n_blocks = numel // 128
        b = np.frombuffer(raw[:payload_bytes], dtype=np.uint8).reshape(n_blocks, 32)
        g0 = (b >> 6) & 3
        g1 = (b >> 4) & 3
        g2 = (b >> 2) & 3
        g3 = b & 3
        unpacked = np.concatenate([g0, g1, g2, g3], axis=1).reshape(N, K)
        unpacked = np.minimum(unpacked, 2)
        codes = TERNARY_TO_HVX[unpacked]
        N_pad = align_up(N, 128)
        scales = np.full(N_pad, scale, dtype=np.float32)
        if N_pad != N:
            scales[N:] = 0.0
        return pack_w2_hvx128(codes), scales

    def read_tq2_0_to_hvx(self, name: str) -> Tuple[bytes, np.ndarray]:
        """Unpack llama.cpp GGML_TYPE_TQ2_0 tensor (256-element blocks: 64 bytes qs + fp16 d)."""
        dims, gtype, _ = self.tensors[name]
        assert gtype == GGML_TQ2_0
        K, N = int(dims[0]), int(dims[1])
        nblk = (N * K) // 256
        raw = np.frombuffer(self.read_tensor_bytes(name, nblk * 66), dtype=np.uint8).reshape(nblk, 66)
        qs = raw[:, :64]
        ds = raw[:, 64:66].copy().view("<f2").astype(np.float32).reshape(N, K // 256)
        # TQ2_0 stores 2-bit codes (0=-1, 1=0, 2=+1) in 4x32 groups per 64 bytes
        # Each 16-byte group unpacks 64 weights (shifts 0, 2, 4, 6)
        qs4 = qs.reshape(nblk, 4, 16)
        parts = [((qs4 >> (2 * s)) & 3) for s in range(4)]
        u = np.concatenate(parts, axis=2).reshape(N, K)
        u = np.minimum(u, 2)
        codes = TERNARY_TO_HVX[u]
        # Per-row scale = mean block scale (exact when tensor scale is uniform across K, e.g. BitNet!)
        N_pad = align_up(N, 128)
        scales = np.zeros(N_pad, dtype=np.float32)
        scales[:N] = np.mean(ds, axis=1)
        return pack_w2_hvx128(codes), scales

    def read_q4_0_to_hvx(self, name: str) -> bytes:
        """Lossless repack of GGUF GGML_TYPE_Q4_0 tensor -> HLLM_DTYPE_Q4_0_HVX128 (zero requantization!)."""
        dims, gtype, _ = self.tensors[name]
        assert gtype == GGML_Q4_0
        K, N = int(dims[0]), int(dims[1])
        nblk = (N * K) // 32
        raw = np.frombuffer(self.read_tensor_bytes(name, nblk * 18), dtype=np.uint8).reshape(nblk, 18)
        d = raw[:, :2].copy().view("<f2").astype(np.float32).reshape(N, K // 32)
        qs = raw[:, 2:]
        lo = qs & 0x0F
        hi = qs >> 4
        # GGML Q4_0 stores first 16 elements in lo nibbles and next 16 in hi nibbles!
        u = np.concatenate([lo, hi], axis=1).reshape(N, K)
        return pack_q4_0_hvx128(u, d)


def dequant_q4_k(raw_bytes: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Vectorized NumPy Q4_K dequantization (144 bytes per 256 weights)."""
    numel = int(np.prod(shape))
    nblk = numel // 256
    raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nblk, 144)
    d = raw[:, 0:2].copy().view("<f2").astype(np.float32)      # (nblk, 1)
    dmin = raw[:, 2:4].copy().view("<f2").astype(np.float32)   # (nblk, 1)
    sc_b = raw[:, 4:16]                                        # (nblk, 12)
    qs = raw[:, 16:144]                                        # (nblk, 128)

    # Unpack 8 6-bit scales and 8 6-bit mins from 12 bytes
    sc = np.empty((nblk, 8), dtype=np.float32)
    mn = np.empty((nblk, 8), dtype=np.float32)
    for j in range(4):
        sc[:, j] = (sc_b[:, j] & 63).astype(np.float32)
        mn[:, j] = (sc_b[:, j + 4] & 63).astype(np.float32)
    for j in range(4, 8):
        sc[:, j] = ((sc_b[:, j + 4] & 0x0F) | ((sc_b[:, j - 4] >> 6) << 4)).astype(np.float32)
        mn[:, j] = ((sc_b[:, j + 4] >> 4) | ((sc_b[:, j] >> 6) << 4)).astype(np.float32)

    out = np.empty((nblk, 256), dtype=np.float32)
    for g in range(4):
        qchunk = qs[:, g * 32 : (g + 1) * 32]
        d1 = (d * sc[:, 2 * g : 2 * g + 1])
        m1 = (dmin * mn[:, 2 * g : 2 * g + 1])
        d2 = (d * sc[:, 2 * g + 1 : 2 * g + 2])
        m2 = (dmin * mn[:, 2 * g + 1 : 2 * g + 2])
        out[:, g * 64 : g * 64 + 32] = d1 * (qchunk & 0x0F).astype(np.float32) - m1
        out[:, g * 64 + 32 : g * 64 + 64] = d2 * (qchunk >> 4).astype(np.float32) - m2
    return out.reshape(shape)


def dequant_q6_k(raw_bytes: bytes, shape: Tuple[int, ...]) -> np.ndarray:
    """Vectorized NumPy Q6_K dequantization (210 bytes per 256 weights)."""
    numel = int(np.prod(shape))
    nblk = numel // 256
    raw = np.frombuffer(raw_bytes, dtype=np.uint8).reshape(nblk, 210)
    ql = raw[:, 0:128]
    qh = raw[:, 128:192]
    sc = raw[:, 192:208].view(np.int8).astype(np.float32)  # (nblk, 16)
    d = raw[:, 208:210].copy().view("<f2").astype(np.float32)  # (nblk, 1)

    out = np.empty((nblk, 256), dtype=np.float32)
    for h in range(2):
        ql_h = ql[:, h * 64 : (h + 1) * 64]
        qh_h = qh[:, h * 32 : (h + 1) * 32]
        sc_h = sc[:, h * 8 : (h + 1) * 8]
        q1 = ((ql_h[:, 0:32] & 0x0F) | (((qh_h >> 0) & 3) << 4)).astype(np.int16) - 32
        q2 = ((ql_h[:, 32:64] & 0x0F) | (((qh_h >> 2) & 3) << 4)).astype(np.int16) - 32
        q3 = ((ql_h[:, 0:32] >> 4) | (((qh_h >> 4) & 3) << 4)).astype(np.int16) - 32
        q4 = ((ql_h[:, 32:64] >> 4) | (((qh_h >> 6) & 3) << 4)).astype(np.int16) - 32
        s01 = np.repeat(sc_h[:, 0:2], 16, axis=1)
        s23 = np.repeat(sc_h[:, 2:4], 16, axis=1)
        s45 = np.repeat(sc_h[:, 4:6], 16, axis=1)
        s67 = np.repeat(sc_h[:, 6:8], 16, axis=1)
        base = h * 128
        out[:, base + 0 : base + 32] = d * s01 * q1
        out[:, base + 32 : base + 64] = d * s23 * q2
        out[:, base + 64 : base + 96] = d * s45 * q3
        out[:, base + 96 : base + 128] = d * s67 * q4
    return out.reshape(shape)


def pack_gguf(gguf_path: Path, out_path: Path, max_seq_override: Optional[int], quant_mode: str):
    t0 = time.time()
    g = GGUFReader(gguf_path)
    arch_str = str(g.kv.get("general.architecture", "llama")).lower()
    if "bitnet" in arch_str:
        arch = ARCH_BITNET
    elif "qwen3" in arch_str:
        arch = ARCH_QWEN3
    elif "qwen2" in arch_str:
        arch = ARCH_QWEN2
    else:
        arch = ARCH_LLAMA

    def kv_get(suffix: str, default=None):
        return g.kv.get(f"{arch_str}.{suffix}", default)

    d_model = int(kv_get("embedding_length"))
    n_layers = int(kv_get("block_count"))
    n_heads = int(kv_get("attention.head_count"))
    n_kv_heads = int(kv_get("attention.head_count_kv", n_heads))
    head_dim = int(kv_get("attention.key_length", d_model // n_heads))
    d_ff = int(kv_get("feed_forward_length"))
    max_seq = int(max_seq_override or kv_get("context_length", 4096))
    rope_theta = float(kv_get("rope.freq_base", 500000.0 if arch == ARCH_BITNET else 10000.0))
    rms_eps = float(kv_get("attention.layer_norm_rms_epsilon", 1e-5))

    emb_dims, _, _ = g.tensors["token_embd.weight"]
    vocab_size = int(emb_dims[1])
    vocab_padded = align_up(vocab_size, 128)
    d_model_pad = align_up(d_model, 128)
    d_ff_pad = align_up(d_ff, 128)
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim

    flags = 0
    if arch in (ARCH_BITNET, ARCH_QWEN2, ARCH_QWEN3):
        flags |= FLAG_ROPE_NEOX
    if arch == ARCH_BITNET:
        flags |= FLAG_HAS_SUB_NORM
        if "25" in arch_str or n_layers == 30:
            flags |= FLAG_ACT_RELU2
    if g.has("blk.0.attn_q.bias"):
        flags |= FLAG_HAS_QKV_BIAS
    if g.has("blk.0.attn_q_norm.weight"):
        flags |= FLAG_HAS_QK_NORM
    tie_embd = not g.has("output.weight")
    if tie_embd:
        flags |= FLAG_TIED_EMBD
    use_q4_0 = (quant_mode == "q4_0")
    if use_q4_0:
        flags |= FLAG_WEIGHTS_Q4_0

    # Build embedded tokenizer from GGUF tokenizer.ggml.* keys
    tokens = g.kv.get("tokenizer.ggml.tokens", [])
    scores = g.kv.get("tokenizer.ggml.scores", [])
    ttypes = g.kv.get("tokenizer.ggml.token_type", [])
    raw_merges = g.kv.get("tokenizer.ggml.merges", [])
    tok_model = str(g.kv.get("tokenizer.ggml.model", "gpt2")).lower()
    tok_type = TOK_SPM_BPE if tok_model == "llama" else TOK_BYTE_BPE

    str_to_id: Dict[str, int] = {s: i for i, s in enumerate(tokens)}
    vocab_entries: List[Tuple[bytes, float, int]] = []
    for i, s in enumerate(tokens):
        sc = float(scores[i]) if i < len(scores) else 0.0
        tt = int(ttypes[i]) if i < len(ttypes) else 1
        fl = 1 if tt in (3, 4) else (2 if tt == 6 else 0)  # 3=control, 4=user_def, 6=byte
        vocab_entries.append((s.encode("utf-8"), sc, fl))

    merges: List[Tuple[int, int, int]] = []
    for m in raw_merges:
        sp = m.split(" ")
        if len(sp) != 2:
            continue
        la = str_to_id.get(sp[0])
        rb = str_to_id.get(sp[1])
        ab = str_to_id.get(sp[0] + sp[1])
        if la is not None and rb is not None and ab is not None:
            merges.append((la, rb, ab))

    tok_blob = serialize_tokenizer_blob(vocab_entries, merges) if vocab_entries else b""
    bos_id = int(g.kv.get("tokenizer.ggml.bos_token_id", -1))
    eos_id = int(g.kv.get("tokenizer.ggml.eos_token_id", -1))
    eot_id = int(g.kv.get("tokenizer.ggml.eot_token_id", str_to_id.get("<|eot_id|>", str_to_id.get("<|im_end|>", -1))))
    pad_id = int(g.kv.get("tokenizer.ggml.padding_token_id", -1))

    print(
        f"[hex-llm-pack] GGUF ({arch_str}): layers={n_layers}, d={d_model}, ff={d_ff}, "
        f"heads={n_heads}/{n_kv_heads}, hd={head_dim}, vocab={vocab_size}, tied={tie_embd}, mode={quant_mode}"
    )

    writer = HllmWriter(out_path)

    print("[hex-llm-pack] Packing token_embd.weight -> HVX Q8_0 coalesced...")
    emb_f32 = g.read_f32("token_embd.weight")
    emb_q8, emb_sc = pack_q8_hvx32_chunked([emb_f32], vocab_size, d_model, vocab_padded, d_model_pad)
    writer.add_tensor("tok_embd", DTYPE_Q8_HVX32, vocab_padded, d_model_pad, emb_q8)
    writer.add_tensor("tok_embd_s", DTYPE_F32, vocab_padded, 1, emb_sc)
    del emb_f32, emb_q8, emb_sc

    if not tie_embd:
        print("[hex-llm-pack] Packing output.weight -> HVX Q8_0 coalesced...")
        lm_f32 = g.read_f32("output.weight")
        lm_q8, lm_sc = pack_q8_hvx32_chunked([lm_f32], vocab_size, d_model, vocab_padded, d_model_pad)
        writer.add_tensor("lm_head", DTYPE_Q8_HVX32, vocab_padded, d_model_pad, lm_q8)
        writer.add_tensor("lm_head_s", DTYPE_F32, vocab_padded, 1, lm_sc)
        del lm_f32, lm_q8, lm_sc

    def pad_f32(arr: np.ndarray, target: int) -> np.ndarray:
        if arr.size == target:
            return arr.astype(np.float32)
        out = np.zeros(target, dtype=np.float32)
        out[: arr.size] = arr
        return out

    writer.add_tensor("output_norm", DTYPE_F32, d_model_pad, 1, pad_f32(g.read_f32("output_norm.weight"), d_model_pad))

    def pack_gguf_linear(gname: str, out_w: str, out_s: str, expect_N: int, expect_K: int):
        _, gtype, _ = g.tensors[gname]
        N_pad = align_up(expect_N, 128)
        K_pad = align_up(expect_K, 128)
        if use_q4_0:
            if gtype == GGML_Q4_0:
                packed = g.read_q4_0_to_hvx(gname)
            else:
                W = g.read_f32(gname)
                packed = quantize_f32_to_q4_0_hvx128(W)
            writer.add_tensor(out_w, DTYPE_Q4_0_HVX128, N_pad, K_pad, packed)
            return
        if gtype == GGML_I2_S:
            packed, scales = g.read_i2_s_to_hvx(gname)
        elif gtype == GGML_TQ2_0:
            packed, scales = g.read_tq2_0_to_hvx(gname)
        else:
            W = g.read_f32(gname)
            packed, scales = quantize_f32_to_w2_hvx128(W, mode=quant_mode)
        writer.add_tensor(out_w, DTYPE_W2_HVX128, N_pad, K_pad, packed)
        writer.add_tensor(out_s, DTYPE_F32, N_pad, 1, scales)

    for il in range(n_layers):
        writer.add_tensor(f"L{il}.attn_norm", DTYPE_F32, d_model_pad, 1, pad_f32(g.read_f32(f"blk.{il}.attn_norm.weight"), d_model_pad))
        writer.add_tensor(f"L{il}.ffn_norm", DTYPE_F32, d_model_pad, 1, pad_f32(g.read_f32(f"blk.{il}.ffn_norm.weight"), d_model_pad))
        if g.has(f"blk.{il}.attn_sub_norm.weight"):
            writer.add_tensor(f"L{il}.attn_sub_norm", DTYPE_F32, align_up(q_dim, 128), 1, pad_f32(g.read_f32(f"blk.{il}.attn_sub_norm.weight"), align_up(q_dim, 128)))
        if g.has(f"blk.{il}.ffn_sub_norm.weight"):
            writer.add_tensor(f"L{il}.ffn_sub_norm", DTYPE_F32, d_ff_pad, 1, pad_f32(g.read_f32(f"blk.{il}.ffn_sub_norm.weight"), d_ff_pad))

        pack_gguf_linear(f"blk.{il}.attn_q.weight", f"L{il}.wq", f"L{il}.sq", q_dim, d_model)
        pack_gguf_linear(f"blk.{il}.attn_k.weight", f"L{il}.wk", f"L{il}.sk", kv_dim, d_model)
        pack_gguf_linear(f"blk.{il}.attn_v.weight", f"L{il}.wv", f"L{il}.sv", kv_dim, d_model)
        pack_gguf_linear(f"blk.{il}.attn_output.weight", f"L{il}.wo", f"L{il}.so", d_model, q_dim)
        pack_gguf_linear(f"blk.{il}.ffn_gate.weight", f"L{il}.wgate", f"L{il}.sgate", d_ff, d_model)
        pack_gguf_linear(f"blk.{il}.ffn_up.weight", f"L{il}.wup", f"L{il}.sup", d_ff, d_model)
        pack_gguf_linear(f"blk.{il}.ffn_down.weight", f"L{il}.wdown", f"L{il}.sdown", d_model, d_ff)

        if g.has(f"blk.{il}.attn_q.bias"):
            writer.add_tensor(f"L{il}.bq", DTYPE_F32, align_up(q_dim, 128), 1, pad_f32(g.read_f32(f"blk.{il}.attn_q.bias"), align_up(q_dim, 128)))
            writer.add_tensor(f"L{il}.bk", DTYPE_F32, align_up(kv_dim, 128), 1, pad_f32(g.read_f32(f"blk.{il}.attn_k.bias"), align_up(kv_dim, 128)))
            writer.add_tensor(f"L{il}.bv", DTYPE_F32, align_up(kv_dim, 128), 1, pad_f32(g.read_f32(f"blk.{il}.attn_v.bias"), align_up(kv_dim, 128)))
        if g.has(f"blk.{il}.attn_q_norm.weight"):
            writer.add_tensor(f"L{il}.q_norm", DTYPE_F32, head_dim, 1, g.read_f32(f"blk.{il}.attn_q_norm.weight"))
            writer.add_tensor(f"L{il}.k_norm", DTYPE_F32, head_dim, 1, g.read_f32(f"blk.{il}.attn_k_norm.weight"))

        if (il + 1) % 5 == 0 or il + 1 == n_layers:
            print(f"[hex-llm-pack] Packed layer {il + 1}/{n_layers} ({time.time() - t0:.1f}s)")

    chat_tmpl = "llama3" if arch == ARCH_BITNET else ("chatml" if arch in (ARCH_QWEN2, ARCH_QWEN3) else "llama3")
    writer.write(
        arch=arch,
        vocab_size=vocab_size,
        vocab_padded=vocab_padded,
        d_model=d_model_pad,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        head_dim=head_dim,
        d_ff=d_ff_pad,
        max_seq=max_seq,
        flags=flags,
        rope_theta=rope_theta,
        rms_norm_eps=rms_eps,
        bos_id=bos_id,
        eos_id=eos_id,
        eot_id=eot_id,
        pad_id=pad_id,
        tok_type=tok_type,
        tok_blob=tok_blob,
        model_name=gguf_path.stem,
        chat_template=chat_tmpl,
    )


def main():
    ap = argparse.ArgumentParser(description="Pack BitNet / Llama / Qwen models into bare-metal Hexagon v73 .hllm format")
    ap.add_argument("input", type=Path, help="Input HF model directory (safetensors) or .gguf file")
    ap.add_argument("-o", "--output", type=Path, required=True, help="Output .hllm file path")
    ap.add_argument("--max-seq", type=int, default=None, help="Override max context length")
    ap.add_argument("--mode", choices=["ternary", "2bit", "q4_0"], default="ternary",
                    help="Quantization mode for non-ternary GGUFs (q4_0 = lossless native block-32 W4A8)")
    ap.add_argument("--scale-mode", choices=["auto", "direct", "invert"], default="auto", help="HF BitNet weight_scale convention")
    args = ap.parse_args()

    if args.input.is_dir():
        pack_hf_bitnet(args.input, args.output, args.max_seq, args.scale_mode)
    elif args.input.suffix.lower() == ".gguf":
        pack_gguf(args.input, args.output, args.max_seq, args.mode)
    else:
        ap.error(f"Unsupported input: {args.input} (expected HF safetensors directory or .gguf file)")


if __name__ == "__main__":
    main()
