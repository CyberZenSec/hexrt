#!/usr/bin/env python3
"""Probe: can onnxruntime's QNN EP drive HTP v73 on this box?"""
import os, sys, tempfile, time
import numpy as np

# Make the QNN libs discoverable before importing ORT.
import onnxruntime_qnn as qnn
libdir = qnn.LIB_DIR_FULL_PATH
os.environ["LD_LIBRARY_PATH"] = libdir + ":" + os.environ.get("LD_LIBRARY_PATH", "")
os.environ.setdefault("ADSP_LIBRARY_PATH", f"{libdir};/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp")
os.environ.setdefault("DSPQUEUE_QUEUE_MONITOR", "2")

import onnxruntime as ort
from onnxruntime.capi import onnxruntime_pybind11_state as st
print("ORT:", ort.__version__, "providers:", ort.get_available_providers())

# Register the QNN EP shared library shipped in onnxruntime_qnn.
if "QNNExecutionProvider" not in ort.get_available_providers():
    st.register_execution_provider_library("QNN", qnn.get_library_path())
print("after register:", ort.get_available_providers())

import onnx
from onnx import helper, TensorProto

# Tiny MatMul model: A[1,64] x B[64,64] -> C[1,64]
A = helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 64])
C = helper.make_tensor_value_info("C", TensorProto.FLOAT, [1, 64])
B = helper.make_tensor("B", TensorProto.FLOAT, [64, 64],
                       np.random.randn(64, 64).astype(np.float32).flatten().tolist())
node = helper.make_node("MatMul", ["A", "B"], ["C"])
graph = helper.make_graph([node], "probe", [A], [C], [B])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
mp = os.path.join(tempfile.gettempdir(), "probe_mm.onnx")
onnx.save(model, mp)

opts = ort.SessionOptions()
opts.log_severity_level = 1
providers = [("QNNExecutionProvider", {
    "backend_path": qnn.get_qnn_htp_path(),
    "htp_backend_type": "HTP",
    "soc_model": "73",
})]
try:
    sess = ort.InferenceSession(mp, sess_options=opts, providers=providers)
    print("session providers on node:", [p for p in sess.get_providers()])
    x = np.random.randn(1, 64).astype(np.float32)
    for _ in range(3):
        t0 = time.perf_counter()
        y = sess.run(None, {"A": x})[0]
        print("run ms:", round((time.perf_counter()-t0)*1000, 3), "shape", y.shape)
    print("RESULT: QNN HTP session OK")
except Exception as e:
    print("RESULT: FAILED ->", type(e).__name__, str(e)[:800])
