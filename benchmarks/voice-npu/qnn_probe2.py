#!/usr/bin/env python3
"""Second QNN HTP probe: register the EP under its real name, force node
assignment onto QNN/HTP, and report the actual providers + any execute error."""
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

libdir = qnn.LIB_DIR_FULL_PATH
os.environ.setdefault("ADSP_LIBRARY_PATH", f"{libdir}:/usr/lib/dsp/cdsp")
os.environ.setdefault("DSPQUEUE_QUEUE_MONITOR", "2")
print("ADSP_LIBRARY_PATH=", os.environ["ADSP_LIBRARY_PATH"])
print("LD_LIBRARY_PATH=", os.environ.get("LD_LIBRARY_PATH"))

print("before:", ort.get_available_providers())
st.register_execution_provider_library("QNN", qnn.get_library_path())
provs = ort.get_available_providers()
print("after:", provs)
ep = next((p for p in provs if "QNN" in p.upper()), None)
print("using EP name:", repr(ep))

# small MatMul model
A = helper.make_tensor_value_info("A", TensorProto.FLOAT, [1, 64])
C = helper.make_tensor_value_info("C", TensorProto.FLOAT, [1, 64])
B = helper.make_tensor("B", TensorProto.FLOAT, [64, 64],
                       np.random.randn(64, 64).astype(np.float32).flatten().tolist())
node = helper.make_node("MatMul", ["A", "B"], ["C"])
graph = helper.make_graph([node], "probe", [A], [C], [B])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
mp = os.path.join(tempfile.gettempdir(), "probe_mm2.onnx")
onnx.save(model, mp)

opts = ort.SessionOptions()
opts.log_severity_level = 1

attempts = [
    {"backend_path": qnn.get_qnn_htp_path()},
    {"backend_path": qnn.get_qnn_htp_path(), "htp_backend_type": "HTP"},
    {"backend_path": qnn.get_qnn_htp_path(), "soc_model": "73"},
    {"backend_path": qnn.get_qnn_htp_path(), "htp_arch": "73"},
    {"backend_path": qnn.get_qnn_htp_path(), "enable_htp_fp16_precision": "1"},
]
for i, po in enumerate(attempts):
    print(f"\n=== attempt {i}: {po} ===")
    try:
        sess = ort.InferenceSession(mp, sess_options=opts, providers=[(ep, po)])
        print("session providers:", sess.get_providers())
        x = np.random.randn(1, 64).astype(np.float32)
        for _ in range(2):
            t0 = time.perf_counter()
            y = sess.run(None, {"A": x})[0]
            print("  run ms:", round((time.perf_counter() - t0) * 1000, 3), "ok", y.shape)
        print("RESULT: OK")
        break
    except Exception as e:
        print("RESULT: FAILED ->", type(e).__name__, str(e)[:1200])
