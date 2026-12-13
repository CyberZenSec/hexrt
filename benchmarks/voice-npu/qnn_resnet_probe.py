#!/usr/bin/env python3
import os, time
import numpy as np
import onnxruntime_qnn as qnn
os.environ["LD_LIBRARY_PATH"] = qnn.LIB_DIR_FULL_PATH + ":" + os.environ.get("LD_LIBRARY_PATH","")
os.environ.setdefault("ADSP_LIBRARY_PATH", f"{qnn.LIB_DIR_FULL_PATH};/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp")
os.environ.setdefault("DSPQUEUE_QUEUE_MONITOR","2")
import onnxruntime as ort
from onnxruntime.capi import onnxruntime_pybind11_state as st
st.register_execution_provider_library("QNN", qnn.get_library_path())

mp = "/tmp/resnet18.onnx"
so = ort.SessionOptions()
so.log_severity_level = 3
prov = [("QNN", {"backend_path": qnn.get_qnn_htp_path()}), "CPUExecutionProvider"]
t0=time.perf_counter()
sess = ort.InferenceSession(mp, sess_options=so, providers=prov)
print("load ms", round((time.perf_counter()-t0)*1000,1))
print("session providers:", sess.get_providers())
x = np.random.randn(1,3,224,224).astype(np.float32)
for i in range(5):
    t0=time.perf_counter(); y=sess.run(None,{sess.get_inputs()[0].name:x})[0]; 
    print(f"run{i} ms", round((time.perf_counter()-t0)*1000,2), "argmax", int(y.argmax()))
