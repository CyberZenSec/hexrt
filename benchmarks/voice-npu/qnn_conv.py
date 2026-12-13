#!/usr/bin/env python3
"""QNN HTP probe with a Conv model (definitely supported) to test if ANY HTP graph executes."""
import os, sys, tempfile, time
import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from onnxruntime.capi import onnxruntime_pybind11_state as st
import onnxruntime_qnn as qnn

opts_kv = dict(a.split("=", 1) for a in sys.argv[1:])

st.register_execution_provider_library("QNN", qnn.get_library_path())
ep = next(p for p in ort.get_available_providers() if "QNN" in p.upper())

A = helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 1, 8, 8])
C = helper.make_tensor_value_info("C", TensorProto.FLOAT, [1, 1, 6, 6])
W = helper.make_tensor("W", TensorProto.FLOAT, [1, 1, 3, 3],
                       np.random.randn(9).astype(np.float32).flatten().tolist())
node = helper.make_node("Conv", ["A", "W"], ["C"], kernel_shape=[3, 3])
graph = helper.make_graph([node], "conv", [A], [C], [W])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
mp = os.path.join(tempfile.gettempdir(), "probe_conv.onnx")
onnx.save(model, mp)

so = ort.SessionOptions()
so.log_severity_level = int(opts_kv.pop("ort_log", "3"))
prov = dict(opts_kv)
if "backend_path" not in prov and "backend_type" not in prov:
    prov["backend_path"] = qnn.get_qnn_htp_path()
print("ENV ADSP=", os.environ.get("ADSP_LIBRARY_PATH"), "DSPQ=", os.environ.get("DSPQUEUE_QUEUE_MONITOR"), flush=True)
print("OPTS=", prov, flush=True)
try:
    sess = ort.InferenceSession(mp, sess_options=so, providers=[(ep, prov)])
    x = np.random.randn(1, 1, 8, 8).astype(np.float32)
    y = sess.run(None, {"A": x})[0]
    print(f"RUN OK providers={sess.get_providers()} out={y.shape}", flush=True)
except Exception as e:
    print("RUN FAILED:", type(e).__name__, str(e)[:800], flush=True)
