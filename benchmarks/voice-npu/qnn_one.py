#!/usr/bin/env python3
"""Run one QNN HTP attempt. Provider options come from argv as k=v.
Env (LD/ADSP/DSPQUEUE) must be set by the caller's shell."""
import os
import sys
import tempfile
import time

import numpy as np
import onnx
from onnx import TensorProto, helper
import onnxruntime as ort
from onnxruntime.capi import onnxruntime_pybind11_state as st
import onnxruntime_qnn as qnn

opts_kv = dict(a.split("=", 1) for a in sys.argv[1:])

st.register_execution_provider_library("QNN", qnn.get_library_path())
ep = next(p for p in ort.get_available_providers() if "QNN" in p.upper())

A = helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 64])
C = helper.make_tensor_value_info("C", TensorProto.FLOAT, [1, 64])
B = helper.make_tensor("B", TensorProto.FLOAT, [64, 64],
                       np.random.randn(64, 64).astype(np.float32).flatten().tolist())
node = helper.make_node("MatMul", ["A", "B"], ["C"])
graph = helper.make_graph([node], "probe", [A], [C], [B])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
mp = os.path.join(tempfile.gettempdir(), "probe_mm3.onnx")
onnx.save(model, mp)

so = ort.SessionOptions()
so.log_severity_level = int(opts_kv.pop("ort_log", "3"))
prov = dict(opts_kv)
if "backend_path" not in prov and "backend_type" not in prov:
    prov["backend_path"] = qnn.get_qnn_htp_path()
print("ENV ADSP=", os.environ.get("ADSP_LIBRARY_PATH"), "DSPQ=", os.environ.get("DSPQUEUE_QUEUE_MONITOR"))
print("OPTS=", prov)
try:
    sess = ort.InferenceSession(mp, sess_options=so, providers=[(ep, prov)])
    x = np.random.randn(1, 64).astype(np.float32)
    ts = []
    for _ in range(5):
        t0 = time.perf_counter()
        y = sess.run(None, {"A": x})[0]
        ts.append((time.perf_counter() - t0) * 1000)
    print(f"RUN OK providers={sess.get_providers()} ms={[round(t,3) for t in ts]}")
except Exception as e:
    print("RUN FAILED:", type(e).__name__, str(e)[:600])
