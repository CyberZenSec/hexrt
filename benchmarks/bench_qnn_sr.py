#!/usr/bin/env python3
import os
import time
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime as ort
import onnxruntime_qnn as qnn_ep


def build_quicksr_nhwc_int8(h: int, w: int, channels: int, inner_layers: int, out_path: str):
    """Build an NHWC uint8-IO AIMET-style QDQ INT8 QuickSRNet-x2 ONNX graph (zero NCHW transposes!)."""
    rng = np.random.default_rng(42)
    inits = []
    nodes = []

    def qdq_weight(name, shape):
        wt = rng.integers(-60, 60, size=shape, dtype=np.int8)
        s = np.array(1.0 / 128.0, dtype=np.float32)
        z = np.array(0, dtype=np.int8)
        inits.extend([
            numpy_helper.from_array(wt, name + "_q"),
            numpy_helper.from_array(s, name + "_s"),
            numpy_helper.from_array(z, name + "_z"),
        ])
        nodes.append(helper.make_node("DequantizeLinear", [name + "_q", name + "_s", name + "_z"], [name + "_dq"]))

    def qdq_act(in_name, out_name, prefix, scale=1.0 / 128.0):
        s = np.array(scale, dtype=np.float32)
        z = np.array(0, dtype=np.uint8)
        inits.extend([
            numpy_helper.from_array(s, prefix + "_s"),
            numpy_helper.from_array(z, prefix + "_z"),
        ])
        nodes.append(helper.make_node("QuantizeLinear", [in_name, prefix + "_s", prefix + "_z"], [prefix + "_q"]))
        nodes.append(helper.make_node("DequantizeLinear", [prefix + "_q", prefix + "_s", prefix + "_z"], [out_name]))

    # Input: NHWC uint8 [1, H, W, 3] -> Transpose to NCHW -> QNN's NhwcTransformer folds it away!
    inits.extend([
        numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), "in_s"),
        numpy_helper.from_array(np.array(0, dtype=np.uint8), "in_z"),
    ])
    nodes.append(helper.make_node("Transpose", ["input"], ["in_nchw"], perm=[0, 3, 1, 2]))
    nodes.append(helper.make_node("DequantizeLinear", ["in_nchw", "in_s", "in_z"], ["x0"]))

    prev = "x0"
    in_c = 3
    for i in range(inner_layers):
        qdq_weight(f"w{i}", (channels, in_c, 3, 3))
        nodes.append(helper.make_node("Conv", [prev, f"w{i}_dq"], [f"c{i}"], pads=[1, 1, 1, 1]))
        nodes.append(helper.make_node("Relu", [f"c{i}"], [f"r{i}"]))
        qdq_act(f"r{i}", f"a{i}", f"act{i}", 1.0 / 128.0)
        prev = f"a{i}"
        in_c = channels

    qdq_weight("w_out", (12, in_c, 3, 3))
    nodes.append(helper.make_node("Conv", [prev, "w_out_dq"], ["c_out"], pads=[1, 1, 1, 1]))
    qdq_act("c_out", "a_out", "act_out", 1.0 / 255.0)
    nodes.append(helper.make_node("DepthToSpace", ["a_out"], ["hr_nchw"], blocksize=2, mode="CRD"))

    inits.extend([
        numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), "out_s"),
        numpy_helper.from_array(np.array(0, dtype=np.uint8), "out_z"),
    ])
    nodes.append(helper.make_node("QuantizeLinear", ["hr_nchw", "out_s", "out_z"], ["out_nchw"]))
    nodes.append(helper.make_node("Transpose", ["out_nchw"], ["output"], perm=[0, 2, 3, 1]))

    graph = helper.make_graph(
        nodes, f"QuickSRNet_{inner_layers + 1}L_{h}p_NHWC_INT8",
        [helper.make_tensor_value_info("input", TensorProto.UINT8, [1, h, w, 3])],
        [helper.make_tensor_value_info("output", TensorProto.UINT8, [1, h * 2, w * 2, 3])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    onnx.save(model, out_path)


def main():
    ort.register_execution_provider_library("QNNExecutionProvider", qnn_ep.get_library_path())
    npu_devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]

    cache_dir = "/opt/hexrt/build/qnn_cache"
    os.makedirs(cache_dir, exist_ok=True)

    configs = [
        ("QuickSR-Small  3L (540p -> 1080p NHWC)", 540,  960, 32, 2),
        ("QuickSR-Small  3L (720p -> 1440p NHWC)", 720, 1280, 32, 2),
        ("QuickSR-Small  3L (900p -> 1800p NHWC)", 900, 1600, 32, 2),
        ("QuickSR-Medium 6L (720p -> 1440p NHWC)", 720, 1280, 32, 5),
        ("QuickSR-Medium 6L (900p -> 1800p NHWC)", 900, 1600, 32, 5),
    ]

    print(f"{'Model (STRICT 100% Hexagon HTP v73)':42s} | {'Compile':>8s} | {'P50':>7s} | {'P95':>7s} | {'FPS':>7s}")
    print("-" * 84)
    for label, h, w, c, inner_layers in configs:
        model_path = f"{cache_dir}/quicksr_{h}p_{inner_layers + 1}L.onnx"
        build_quicksr_nhwc_int8(h, w, c, inner_layers, model_path)

        so = ort.SessionOptions()
        so.log_severity_level = 3
        so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        opts = {
            "backend_type": "htp",
            "htp_performance_mode": "burst",
            "vtcm_mb": "8",
            "rpc_control_latency": "10",
            "htp_graph_finalization_optimization_mode": "3",
        }
        so.add_provider_for_devices(npu_devs, opts)
        t0 = time.perf_counter()
        sess = ort.InferenceSession(model_path, sess_options=so)
        t_comp = (time.perf_counter() - t0) * 1000.0

        x = np.random.randint(0, 255, size=(1, h, w, 3), dtype=np.uint8)
        y = np.empty((1, h * 2, w * 2, 3), dtype=np.uint8)
        io = sess.io_binding()
        io.bind_cpu_input("input", x)
        io.bind_output("output", "cpu", 0, np.uint8, y.shape, y.ctypes.data)
        for _ in range(8):
            sess.run_with_iobinding(io)
        ts = []
        for _ in range(80):
            s0 = time.perf_counter()
            sess.run_with_iobinding(io)
            ts.append((time.perf_counter() - s0) * 1000.0)
        ts.sort()
        p50 = ts[len(ts) // 2]
        p95 = ts[int(len(ts) * 0.95)]
        print(f"{label:42s} | {t_comp:6.0f}ms | {p50:5.2f}ms | {p95:5.2f}ms | {1000.0 / p50:7.1f}", flush=True)


if __name__ == "__main__":
    main()
