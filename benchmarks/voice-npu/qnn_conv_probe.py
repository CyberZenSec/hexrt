#!/usr/bin/env python3
import os, time, tempfile
import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
import onnxruntime_qnn as qnn
os.environ["LD_LIBRARY_PATH"] = qnn.LIB_DIR_FULL_PATH + ":" + os.environ.get("LD_LIBRARY_PATH","")
os.environ.setdefault("ADSP_LIBRARY_PATH", f"{qnn.LIB_DIR_FULL_PATH};/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp")
os.environ.setdefault("DSPQUEUE_QUEUE_MONITOR","2")
import onnxruntime as ort
from onnxruntime.capi import onnxruntime_pybind11_state as st
st.register_execution_provider_library("QNN", qnn.get_library_path())

# Conv(3->8,k3,s1) -> Relu -> GlobalAvgPool -> Flatten -> Gemm(8->4), static shapes
W = numpy_helper.from_array(np.random.randn(8,3,3,3).astype(np.float32), "W")
B = numpy_helper.from_array(np.random.randn(8).astype(np.float32), "B")
W2 = numpy_helper.from_array(np.random.randn(4,8).astype(np.float32), "W2")
B2 = numpy_helper.from_array(np.random.randn(4).astype(np.float32), "B2")
nodes = [
 helper.make_node("Conv",["X","W","B"],["c"],kernel_shape=[3,3],pads=[1,1,1,1]),
 helper.make_node("Relu",["c"],["r"]),
 helper.make_node("GlobalAveragePool",["r"],["g"]),
 helper.make_node("Flatten",["g"],["f"],axis=1),
 helper.make_node("Gemm",["f","W2","B2"],["Y"],transB=1),
]
X = helper.make_tensor_value_info("X",TensorProto.FLOAT,[1,3,64,64])
Y = helper.make_tensor_value_info("Y",TensorProto.FLOAT,[1,4])
g = helper.make_graph(nodes,"convprobe",[X],[Y],[W,B,W2,B2])
m = helper.make_model(g,opset_imports=[helper.make_opsetid("",13)])
onnx.save(m,"/tmp/convprobe.onnx")
so=ort.SessionOptions(); so.log_severity_level=3
sess=ort.InferenceSession("/tmp/convprobe.onnx",sess_options=so,providers=[("QNN",{"backend_path":qnn.get_qnn_htp_path()}),"CPUExecutionProvider"])
print("providers:",sess.get_providers())
x=np.random.randn(1,3,64,64).astype(np.float32)
for i in range(5):
    t0=time.perf_counter(); y=sess.run(None,{"X":x})[0]; print(f"run{i}",round((time.perf_counter()-t0)*1000,3),"ms",y.shape)
print("OK")
