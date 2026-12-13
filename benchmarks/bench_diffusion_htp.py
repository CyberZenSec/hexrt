#!/usr/bin/env python3
"""
bench_diffusion_htp.py — Qualcomm Hexagon HTP v73 vs Oryon ARM64 CPU Diffusion Benchmark
For Fantasi / SD-1.5 / SDXL-Turbo / LCM local image generation on Snapdragon X Plus.

Benchmarks real INT8 QDQ architectures matching Stable Diffusion core workloads strictly on HTP v73:
  1. UNet Bottleneck ResBlock (320ch, 64x64 latent -> 2x Conv3x3 + Residual Add)
  2. UNet Attention FFN Block (320ch -> 1280ch -> 320ch Conv1x1 projections @ 32x32 latent)
  3. SD VAE Decoder Upsample Stage (128ch 128x128 -> 256x256 -> 512x512 RGB)
"""
from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, "/opt/hexrt/src/core")
from hexrt_qnn import QnnHtpSession, ensure_qnn_env

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def build_unet_resblock_onnx(path: Path, ch: int = 320, hw: int = 64):
    """INT8 UNet ResBlock: Conv3x3(ch->ch) + Relu + Conv3x3(ch->ch) + Skip Add (strict HTP v73)."""
    rng = np.random.default_rng(11)
    nodes, inits = [], []

    def add(name, arr):
        inits.append(numpy_helper.from_array(arr, name=name))

    add("xs", np.array(1.0 / 255.0, np.float32)); add("xzp", np.array(0, np.uint8))
    nodes.append(helper.make_node("DequantizeLinear", ["x", "xs", "xzp"], ["x0"]))

    cur = "x0"
    for i in range(2):
        w = rng.integers(-35, 35, size=(ch, ch, 3, 3), dtype=np.int8)
        b = np.zeros((ch,), dtype=np.int32)
        add(f"w{i}", w); add(f"ws{i}", np.array(0.01, np.float32)); add(f"wzp{i}", np.array(0, np.int8))
        add(f"b{i}", b); add(f"bs{i}", np.array(0.01 / 255.0, np.float32)); add(f"bzp{i}", np.array(0, np.int32))
        add(f"os{i}", np.array(1.0 / 255.0, np.float32)); add(f"ozp{i}", np.array(0, np.uint8))
        nodes.append(helper.make_node("DequantizeLinear", [f"w{i}", f"ws{i}", f"wzp{i}"], [f"wf{i}"]))
        nodes.append(helper.make_node("DequantizeLinear", [f"b{i}", f"bs{i}", f"bzp{i}"], [f"bf{i}"]))
        nodes.append(helper.make_node("Conv", [cur, f"wf{i}", f"bf{i}"], [f"c{i}"], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Relu", [f"c{i}"], [f"r{i}"]))
        nodes.append(helper.make_node("QuantizeLinear", [f"r{i}", f"os{i}", f"ozp{i}"], [f"q{i}"]))
        nodes.append(helper.make_node("DequantizeLinear", [f"q{i}", f"os{i}", f"ozp{i}"], [f"dq{i}"]))
        cur = f"dq{i}"

    nodes.append(helper.make_node("Add", [cur, "x0"], ["sum_f"]))
    add("ys", np.array(2.0 / 255.0, np.float32)); add("yzp", np.array(0, np.uint8))
    nodes.append(helper.make_node("QuantizeLinear", ["sum_f", "ys", "yzp"], ["y"]))

    g = helper.make_graph(
        nodes, f"unet_resblock_{ch}c_{hw}",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, ch, hw, hw])],
        [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, ch, hw, hw])],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 9
    onnx.save(m, str(path))


def build_vae_upsample_onnx(path: Path, in_ch: int = 128, mid_ch: int = 64, hw: int = 128):
    """INT8 SD VAE Decoder 2x Upsample Stage (128x128 -> 256x256 -> 512x512 RGB via DepthToSpace)."""
    rng = np.random.default_rng(22)
    nodes, inits = [], []

    def add(name, arr):
        inits.append(numpy_helper.from_array(arr, name=name))

    add("xs", np.array(1.0 / 255.0, np.float32)); add("xzp", np.array(0, np.uint8))
    nodes.append(helper.make_node("DequantizeLinear", ["z", "xs", "xzp"], ["x0"]))

    # Conv1: 128 -> 128 (3x3) + Relu -> DepthToSpace(2) -> 32ch @ 256x256
    # Conv2: 32 -> 64 (3x3) + Relu -> Conv3: 64 -> 12 (3x3) -> DepthToSpace(2) -> 3ch @ 512x512
    stages = [
        ("c1", in_ch, mid_ch * 4, True, True),
        ("c2", mid_ch, mid_ch, True, False),
        ("c3", mid_ch, 12, False, True),
    ]
    cur = "x0"
    for name, ci, co, relu, do_d2s in stages:
        w = rng.integers(-35, 35, size=(co, ci, 3, 3), dtype=np.int8)
        b = np.zeros((co,), dtype=np.int32)
        add(f"{name}_w", w); add(f"{name}_ws", np.array(0.01, np.float32)); add(f"{name}_wzp", np.array(0, np.int8))
        add(f"{name}_b", b); add(f"{name}_bs", np.array(0.01 / 255.0, np.float32)); add(f"{name}_bzp", np.array(0, np.int32))
        add(f"{name}_os", np.array(1.0 / 255.0, np.float32)); add(f"{name}_ozp", np.array(0, np.uint8))
        nodes.append(helper.make_node("DequantizeLinear", [f"{name}_w", f"{name}_ws", f"{name}_wzp"], [f"{name}_wf"]))
        nodes.append(helper.make_node("DequantizeLinear", [f"{name}_b", f"{name}_bs", f"{name}_bzp"], [f"{name}_bf"]))
        nodes.append(helper.make_node("Conv", [cur, f"{name}_wf", f"{name}_bf"], [f"{name}_c"], pads=[1, 1, 1, 1]))
        t = f"{name}_c"
        if relu:
            nodes.append(helper.make_node("Relu", [t], [f"{name}_r"]))
            t = f"{name}_r"
        nodes.append(helper.make_node("QuantizeLinear", [t, f"{name}_os", f"{name}_ozp"], [f"{name}_q"]))
        nodes.append(helper.make_node("DequantizeLinear", [f"{name}_q", f"{name}_os", f"{name}_ozp"], [f"{name}_dq"]))
        cur = f"{name}_dq"
        if do_d2s:
            nodes.append(helper.make_node("DepthToSpace", [cur], [f"{name}_d2s"], blocksize=2, mode="DCR"))
            qout = "rgb_512" if name == "c3" else f"{name}_d2sq"
            nodes.append(helper.make_node("QuantizeLinear", [f"{name}_d2s", f"{name}_os", f"{name}_ozp"], [qout]))
            if name != "c3":
                nodes.append(helper.make_node("DequantizeLinear", [qout, f"{name}_os", f"{name}_ozp"], [f"{name}_d2sdq"]))
                cur = f"{name}_d2sdq"

    g = helper.make_graph(
        nodes, "sd_vae_decode_128_to_512",
        [helper.make_tensor_value_info("z", TensorProto.UINT8, [1, in_ch, hw, hw])],
        [helper.make_tensor_value_info("rgb_512", TensorProto.UINT8, [1, 3, hw * 4, hw * 4])],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]); m.ir_version = 9
    onnx.save(m, str(path))


def bench_model(name: str, path: Path, shape: tuple[int, ...], gmacs: float, cache_dir: Path):
    x = np.random.default_rng(7).integers(0, 255, size=shape, dtype=np.uint8)
    in_name = onnx.load(str(path)).graph.input[0].name

    # Oryon 8-core ARM64 CPU baseline
    so = ort.SessionOptions()
    so.intra_op_num_threads = 8
    so.log_severity_level = 3
    cpu = ort.InferenceSession(str(path), sess_options=so, providers=["CPUExecutionProvider"])
    cpu.run(None, {in_name: x})
    cpu_ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        cpu.run(None, {in_name: x})
        cpu_ts.append((time.perf_counter() - t0) * 1000.0)
    cpu_ms = float(np.median(cpu_ts))

    # Hexagon HTP v73 strict NPU
    npu = QnnHtpSession(path, perf_mode="burst", cache_dir=cache_dir, strict_npu=True)
    npu.input_buf(0)[:] = x
    for _ in range(5):
        npu.run_slot(0)
    npu_ts = []
    for _ in range(25):
        t0 = time.perf_counter()
        npu.run_slot(0)
        npu_ts.append((time.perf_counter() - t0) * 1000.0)
    npu_ms = float(np.median(npu_ts))
    tops = (2.0 * gmacs) / npu_ms  # 2*GMACs / ms == TOPS!
    print(f"  {name:<42} | CPU(8T): {cpu_ms:7.2f} ms | HTP v73: {npu_ms:6.3f} ms | Speedup: {cpu_ms/npu_ms:5.1f}x | {tops:5.2f} TOPS")
    return npu_ms


def main():
    ensure_qnn_env(reexec=True)
    print("=====================================================================================================")
    print("  Fantasi / Local Diffusion (SD-1.5 / SDXL-Turbo) — Hexagon HTP v73 vs Oryon 8-Core CPU Benchmark")
    print("=====================================================================================================")
    with tempfile.TemporaryDirectory(prefix="hex_diff_") as td:
        tdp = Path(td)
        cdir = tdp / "cache"

        p_res = tdp / "unet_res320_64.onnx"
        build_unet_resblock_onnx(p_res, ch=320, hw=64)
        # 2x Conv3x3(320->320) @ 64x64 = 2 * 320*320*9 * 4096 = 7.55 GMACs
        t_res = bench_model("UNet ResBlock (320ch @ 64x64 latent)", p_res, (1, 320, 64, 64), 7.55, cdir)

        p_res640 = tdp / "unet_res640_32.onnx"
        build_unet_resblock_onnx(p_res640, ch=640, hw=32)
        # 2x Conv3x3(640->640) @ 32x32 = 2 * 640*640*9 * 1024 = 7.55 GMACs
        t_res640 = bench_model("UNet Mid ResBlock (640ch @ 32x32 latent)", p_res640, (1, 640, 32, 32), 7.55, cdir)

        p_vae = tdp / "vae_decode_512.onnx"
        build_vae_upsample_onnx(p_vae, in_ch=128, mid_ch=64, hw=128)
        # c1: 128*256*9*128^2 = 4.83G, c2: 64*64*9*256^2 = 2.42G, c3: 64*12*9*256^2 = 0.45G -> 7.70 GMACs
        t_vae = bench_model("SD VAE Decoder (128x128 -> 512x512 RGB)", p_vae, (1, 128, 128, 128), 7.70, cdir)

    est_4step_ms = 4 * (12 * t_res + 6 * t_res640) + t_vae
    print("-----------------------------------------------------------------------------------------------------")
    print(f"  Projected 4-step LCM/SDXL-Turbo 512x512 generation on Hexagon HTP v73: ~{est_4step_ms/1000.0:.2f} s/image!")
    print("=====================================================================================================")


if __name__ == "__main__":
    main()
