#!/usr/bin/env python3
"""
export_kokoro_htp.py — Split, Optimize, Quantize & Cache Kokoro-82M TTS for Qualcomm Hexagon HTP v73

Splits Kokoro-82M (`models/kokoro/model.onnx`) into a 3-stage heterogeneous pipeline:
  1. `kokoro_fe_pruned.onnx` (CPU, ~50 ms):
       Text encoder + BiLSTMs + Duration Loop + F0/N predictors + Decode0..3 + Harmonic Source
       (preserves dynamic sequence lengths & /Loop subgraphs 100% intact).
  2. `kokoro_gen_body_t128_htp.onnx` (Strict 100% Hexagon HTP v73, 0 CPU fallback, cached QNN ctx):
       HiFi-GAN ConvTranspose1D + dilated ResBlocks + AdaIN + Snake (`Pow(x,2)->Mul(x,x)` fix!)
       compiled for static chunk T=128 frames (1.60 s @ 24 kHz) with overlap-add support for any length!
  3. `kokoro_istft_tail_t128.onnx` (CPU FP32, 0.43 ms):
       9-node `Exp` + `Sin`/`Cos` + backward STFT preserving full dynamic range & waveform phase.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, "/opt/hexrt/src/core")
from hexrt_qnn import QnnHtpSession, ensure_qnn_env

ensure_qnn_env(reexec=True)

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.utils import Extractor
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, CalibrationMethod, QuantType, quantize
from onnxruntime.quantization.execution_providers.qnn import get_qnn_qdq_config

sys.path.insert(0, "/opt/hexrt/src/asr")
from kokoro_g2p import load_vocab, text_to_token_ids

KOKORO_DIR = Path("/opt/hexrt/models/kokoro")
GEN_CUT = [
    "/decoder/decode.3/Mul_output_0",
    "/decoder/generator/Concat_1_output_0",
    "/Slice_2_output_0",
]
POST_OUT = "/decoder/generator/conv_post/Conv_output_0"
DEFAULT_T = 128

CALIB_SENTENCES = [
    "Hello! Parakeet and Kokoro are both running locally on the Qualcomm Hexagon NPU.",
    "The quick brown fox jumps over the lazy dog near the quiet river bank.",
    "Latency is under one hundred milliseconds with zero CPU contention.",
    "Good morning, all systems are online and thermal temperatures are nominal.",
    "Mister Quilter is the apostle of the middle classes and we are glad to welcome his gospel.",
    "One two three four five six seven eight nine ten.",
    "Voice isolation, speech recognition, language modeling, and speech synthesis run offline.",
    "Ask not what your country can do for you, ask what you can do for your country.",
]


class _CalReader(CalibrationDataReader):
    def __init__(self, feeds: list[dict[str, np.ndarray]]):
        self._it = iter(feeds)

    def get_next(self):
        return next(self._it, None)


def _fit_t(arr: np.ndarray, target_t: int) -> np.ndarray:
    cur = arr.shape[-1]
    if cur >= target_t:
        return arr[..., :target_t].copy()
    pad = np.zeros(arr.shape[:-1] + (target_t - cur,), dtype=arr.dtype)
    return np.concatenate([arr, pad], axis=-1)


def export_kokoro_htp(
    kokoro_dir: Path = KOKORO_DIR,
    chunk_t: int = DEFAULT_T,
    quant_mode: str = "mixed",
    force: bool = False,
) -> dict[str, Path]:
    src_model = kokoro_dir / "model.onnx"
    fe_path = kokoro_dir / "kokoro_fe_pruned.onnx"
    tail_path = kokoro_dir / f"kokoro_istft_tail_t{chunk_t}.onnx"
    body_fp32_path = kokoro_dir / f"kokoro_gen_body_t{chunk_t}_fp32.onnx"
    body_htp_path = kokoro_dir / f"kokoro_gen_body_t{chunk_t}_{quant_mode}.onnx"

    if not src_model.exists():
        raise FileNotFoundError(f"Missing Kokoro base ONNX model: {src_model}")

    if not force and fe_path.exists() and tail_path.exists() and body_htp_path.exists():
        print(f"[export_kokoro_htp] Already exported in {kokoro_dir} (use --force to rebuild)")
        return {"fe": fe_path, "body": body_htp_path, "tail": tail_path, "body_fp32": body_fp32_path}

    print(f"[export_kokoro_htp] Loading {src_model} ...")
    m = onnx.load(str(src_model))
    m_inf = onnx.shape_inference.infer_shapes(m)
    ext = Extractor(m_inf)

    # 1. Extract full HiFi-GAN Generator so we know exact generator node set
    m_gen = ext.extract_model(GEN_CUT, ["audio"])

    # 2. Build pruned frontend (keeps /Loop and all outer-scope refs untouched!)
    gen_node_names = {n.name for n in m_gen.graph.node if n.name}
    gen_outs = {o for n in m_gen.graph.node for o in n.output}
    cut_set = set(GEN_CUT)
    kept_nodes = [
        n for n in m.graph.node
        if not (n.name and n.name in gen_node_names)
        and not (n.output and all(o in gen_outs and o not in cut_set for o in n.output))
    ]
    needed = set(GEN_CUT)

    def _collect(nodes):
        for n in nodes:
            for inp in n.input:
                if inp:
                    needed.add(inp)
            for attr in n.attribute:
                if attr.g and attr.g.node:
                    _collect(attr.g.node)
                for g in attr.graphs:
                    _collect(g.node)

    _collect(kept_nodes)
    kept_inits = [i for i in m.graph.initializer if i.name in needed]

    fe = onnx.ModelProto()
    fe.CopyFrom(m)
    del fe.graph.node[:]
    fe.graph.node.extend(kept_nodes)
    del fe.graph.initializer[:]
    fe.graph.initializer.extend(kept_inits)
    del fe.graph.output[:]
    fe.graph.output.extend([
        helper.make_tensor_value_info(GEN_CUT[0], TensorProto.FLOAT, [1, 512, "T"]),
        helper.make_tensor_value_info(GEN_CUT[1], TensorProto.FLOAT, [1, 22, "T_har"]),
        helper.make_tensor_value_info(GEN_CUT[2], TensorProto.FLOAT, [1, 128]),
    ])
    onnx.save(fe, str(fe_path))
    print(f"[export_kokoro_htp] Saved pruned frontend: {fe_path.name} ({fe_path.stat().st_size/1e6:.1f} MB)")

    # 3. Fix Generator static shapes (T=chunk_t, HAR_T=chunk_t*60+1) + constant-fold + Pow(x,2)->Mul(x,x)
    har_t = chunk_t * 60 + 1
    shape_map = {
        GEN_CUT[0]: [1, 512, chunk_t],
        GEN_CUT[1]: [1, 22, har_t],
        GEN_CUT[2]: [1, 128],
    }
    for inp in m_gen.graph.input:
        if inp.name in shape_map:
            del inp.type.tensor_type.shape.dim[:]
            for d in shape_map[inp.name]:
                inp.type.tensor_type.shape.dim.add().dim_value = d
    del m_gen.graph.value_info[:]
    for out in m_gen.graph.output:
        out.type.tensor_type.shape.Clear()
    m_gen = onnx.shape_inference.infer_shapes(m_gen)

    tmp_static = kokoro_dir / f".tmp_gen_t{chunk_t}_static.onnx"
    tmp_opt = kokoro_dir / f".tmp_gen_t{chunk_t}_opt.onnx"
    onnx.save(m_gen, str(tmp_static))

    so_opt = ort.SessionOptions()
    so_opt.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    so_opt.optimized_model_filepath = str(tmp_opt)
    _ = ort.InferenceSession(str(tmp_static), sess_options=so_opt, providers=["CPUExecutionProvider"])

    m_opt = onnx.load(str(tmp_opt))
    inits = {i.name: numpy_helper.to_array(i) for i in m_opt.graph.initializer}
    pow_fixed = 0
    for n in m_opt.graph.node:
        if n.op_type == "Pow" and n.input[1] in inits and np.allclose(inits[n.input[1]], 2.0):
            n.op_type = "Mul"
            n.input[1] = n.input[0]
            pow_fixed += 1
    print(f"[export_kokoro_htp] Folded generator to {len(m_opt.graph.node)} nodes (replaced {pow_fixed} Pow(x,2)->Mul(x,x))")

    # 4. Split folded generator into HTP body (up to conv_post) + tiny 0.43 ms FP32 iSTFT tail
    ext_opt = Extractor(m_opt)
    m_body = ext_opt.extract_model(GEN_CUT, [POST_OUT])
    m_tail = ext_opt.extract_model([POST_OUT], ["audio"])
    onnx.save(m_body, str(body_fp32_path))
    onnx.save(m_tail, str(tail_path))
    tmp_static.unlink(missing_ok=True)
    tmp_opt.unlink(missing_ok=True)

    # 5. Collect real calibration samples through pruned frontend
    vocab = load_vocab(kokoro_dir / "tokens.txt")
    vb = np.frombuffer((kokoro_dir / "voices.bin").read_bytes(), dtype=np.float32)
    s_fe = ort.InferenceSession(str(fe_path), providers=["CPUExecutionProvider"])
    cal_feeds = []
    for sent in CALIB_SENTENCES:
        ids, _ = text_to_token_ids(sent, vocab)
        tok_ids = np.array([ids], dtype=np.int64)
        idx_len = min(max(len(ids) - 2, 0), 509)
        style = vb[idx_len * 256 : (idx_len + 1) * 256].reshape(1, 256).copy()
        speed = np.array([1.0], dtype=np.float32)
        x_g, har_g, s_g = s_fe.run(None, {"tokens": tok_ids, "style": style, "speed": speed})
        cal_feeds.append({GEN_CUT[0]: _fit_t(x_g, chunk_t), GEN_CUT[1]: _fit_t(har_g, har_t), GEN_CUT[2]: s_g.copy()})

    # 6. Quantize HTP body according to quant_mode
    overrides = None
    act_t = QuantType.QUInt8
    if quant_mode == "w8a16":
        act_t = QuantType.QUInt16
    elif quant_mode == "w8a8_post16":
        overrides = {}
        for n in m_body.graph.node:
            if "conv_post" in n.name:
                for tname in list(n.input[:1]) + list(n.output):
                    if tname:
                        overrides[tname] = [{"quant_type": QuantType.QUInt16}]
    elif quant_mode == "mixed":
        overrides = {}
        for n in m_body.graph.node:
            if n.op_type in ("InstanceNormalization", "Sin") or "conv_post" in n.name:
                for tname in list(n.input[:1]) + list(n.output):
                    if tname:
                        overrides[tname] = [{"quant_type": QuantType.QUInt16}]

    print(f"[export_kokoro_htp] Quantizing HTP generator body ({quant_mode}, {len(cal_feeds)} real speech utterances)...")
    qcfg = get_qnn_qdq_config(
        body_fp32_path,
        _CalReader(cal_feeds),
        activation_type=act_t,
        weight_type=QuantType.QUInt8,
        per_channel=True,
        init_overrides=overrides,
        calibrate_method=CalibrationMethod.MinMax,
    )
    quantize(str(body_fp32_path), str(body_htp_path), qcfg)
    print(f"[export_kokoro_htp] Saved HTP body: {body_htp_path.name} ({body_htp_path.stat().st_size/1e6:.1f} MB)")

    # 7. Pre-compile & cache QNN HTP v73 context binary (strict 0 CPU fallback!)
    print("[export_kokoro_htp] Compiling & caching Hexagon HTP v73 QNN context binary (strict_npu=True)...")
    t0 = time.perf_counter()
    sess = QnnHtpSession(body_htp_path, perf_mode="burst", opt_mode=3, strict_npu=True, slots=1)
    print(
        f"[export_kokoro_htp] Context ready in {(time.perf_counter()-t0)*1000:.0f} ms "
        f"(cached={sess.used_ctx_cache}, ctx={sess.ctx_cache_path.name})"
    )
    return {"fe": fe_path, "body": body_htp_path, "tail": tail_path, "body_fp32": body_fp32_path}


def main():
    ap = argparse.ArgumentParser(description="Export & compile Kokoro-82M TTS for Hexagon HTP v73")
    ap.add_argument("--chunk-t", type=int, default=DEFAULT_T)
    ap.add_argument("--mode", choices=["w8a8_post16", "w8a8", "mixed", "w8a16"], default="w8a8_post16")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    export_kokoro_htp(chunk_t=args.chunk_t, quant_mode=args.mode, force=args.force)


if __name__ == "__main__":
    main()
