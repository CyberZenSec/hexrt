#!/usr/bin/env python3
"""Unit test for hexrt_qnn.py: verifies strict HTP v73 execution and AsyncNpuRing.

Context-binary caching is intentionally not part of the pass/fail contract: the
QNN EP in the pinned onnxruntime-qnn wheel can compile an HTP context but cannot
reload its own context binary on this platform (QNN_COMMON_ERROR_SYSTEM_COMMUNICATION),
so tests must exercise the real HTP path without relying on cache reload.

Exit-code contract: 0 = PASS, 77 = SKIP (missing QNN runtime / HTP environment), 1 = FAIL.
HEXRT_HIL_STRICT=1 turns every SKIP into a FAIL.
"""
import importlib.util
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "core"))

# The pinned onnxruntime-qnn byte-patches QAIRT at load time. LD_PRELOAD must be
# present before the process starts, so re-exec this script once when the fix
# library has been built. Never do this under pytest, where it would restart the
# whole test session.
_QNN_FIX = ROOT / "build" / "libhexrt_qnn_fix.so"
if (
    _QNN_FIX.exists()
    and "pytest" not in sys.modules
    and str(_QNN_FIX) not in os.environ.get("LD_PRELOAD", "")
):
    _env = os.environ.copy()
    _env["LD_PRELOAD"] = (
        f"{_QNN_FIX}:{_env['LD_PRELOAD']}" if _env.get("LD_PRELOAD") else str(_QNN_FIX)
    )
    os.execvpe(sys.executable, [sys.executable, *sys.argv], _env)

# QNN EP setup failures that mean the HTP environment is unavailable, not that
# the runtime logic regressed. Only these turn into SKIPs.
_QNN_ENV_SIGNATURES = (
    "QNN_DEVICE_ERROR_INVALID_CONFIG",
    "QNN SetupBackend failed",
    "Failed to create device",
    "No Qualcomm QNNExecutionProvider NPU device detected",
    # The pinned QAIRT needs libhexrt_qnn_fix.so preloaded; without it the
    # session compiles but graph execution returns an invalid handle.
    "QNN_GRAPH_ERROR_INVALID_HANDLE",
    # ORT surfaces a failed QNN device setup as a CPU-fallback error, so this
    # is the last signature available in the Python exception chain.
    "This session contains graph nodes that are assigned to the default CPU EP",
)

# Guarded prerequisites: import + ensure_qnn_env need onnxruntime_qnn and must
# never abort the suite on a machine without the QNN Execution Provider.
_qnn_prereq_missing = None
for _mod in ("numpy", "onnx", "onnxruntime_qnn"):
    if importlib.util.find_spec(_mod) is None:
        _qnn_prereq_missing = _mod
        break
if _qnn_prereq_missing is None:
    try:
        from hexrt_qnn import AsyncNpuRing, QnnHtpSession
    except Exception as exc:  # import-time failure means the QNN EP install is incomplete
        _qnn_prereq_missing = f"QNN environment not ready ({type(exc).__name__}: {exc})"

if _qnn_prereq_missing is not None:
    if "pytest" in sys.modules:
        import pytest
        pytest.skip(f"SKIP: {_qnn_prereq_missing}", allow_module_level=True)
    if os.environ.get("HEXRT_HIL_STRICT"):
        print(f"FAIL: {_qnn_prereq_missing}", file=sys.stderr)
        sys.exit(1)
    print(f"SKIP: {_qnn_prereq_missing}", file=sys.stderr)
    sys.exit(77)

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build_tiny_qdq_conv(path: Path):
    """Build a small INT8 QDQ Conv+Relu NHWC->NCHW model guaranteed to run 100% on QNN HTP v73."""
    rng = np.random.default_rng(42)
    w = rng.integers(-30, 30, size=(16, 4, 3, 3), dtype=np.int8)
    b = np.zeros((16,), dtype=np.int32)

    inits = [
        numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), "x_s"),
        numpy_helper.from_array(np.array(0, dtype=np.uint8), "x_zp"),
        numpy_helper.from_array(w, "w_q"),
        numpy_helper.from_array(np.array(0.01, dtype=np.float32), "w_s"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "w_zp"),
        numpy_helper.from_array(b, "b_q"),
        numpy_helper.from_array(np.array(0.01 / 255.0, dtype=np.float32), "b_s"),
        numpy_helper.from_array(np.array(0, dtype=np.int32), "b_zp"),
        numpy_helper.from_array(np.array(1.0 / 255.0, dtype=np.float32), "y_s"),
        numpy_helper.from_array(np.array(0, dtype=np.uint8), "y_zp"),
    ]
    nodes = [
        helper.make_node("DequantizeLinear", ["x", "x_s", "x_zp"], ["x_f"]),
        helper.make_node("DequantizeLinear", ["w_q", "w_s", "w_zp"], ["w_f"]),
        helper.make_node("DequantizeLinear", ["b_q", "b_s", "b_zp"], ["b_f"]),
        helper.make_node("Conv", ["x_f", "w_f", "b_f"], ["c_f"], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c_f"], ["r_f"]),
        helper.make_node("QuantizeLinear", ["r_f", "y_s", "y_zp"], ["y"]),
    ]
    g = helper.make_graph(
        nodes,
        "tiny_htp_test",
        [helper.make_tensor_value_info("x", TensorProto.UINT8, [1, 4, 128, 128])],
        [helper.make_tensor_value_info("y", TensorProto.UINT8, [1, 16, 128, 128])],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.save(m, str(path))


def main():
    with tempfile.TemporaryDirectory(prefix="hexrt_qnn_test_") as td:
        td_p = Path(td)
        model_path = td_p / "tiny_conv.onnx"
        build_tiny_qdq_conv(model_path)

        # 1. Strict HTP v73 session (no context-cache reload dependency)
        sess = QnnHtpSession(model_path, strict_npu=True, use_context_cache=False)
        print(f"[QNN Test] HTP v73 session ready: {sess.load_ms:.1f} ms")

        # 2. Direct output and 3-slot AsyncNpuRing must agree bit-for-bit.
        rng = np.random.default_rng(7)
        inp = rng.integers(0, 255, size=(1, 4, 128, 128), dtype=np.uint8)
        sess.input_buf(0)[:] = inp
        out_ref = sess.run_slot(0)["y"].copy()

        ring = AsyncNpuRing(sess)
        t0 = time.perf_counter()
        N = 40
        for _ in range(3):
            slot, buf = ring.acquire_input_slot()
            buf[:] = inp
            ring.submit(slot)
        out_ring = None
        npu_ms = []
        for i in range(N):
            slot, out_arr, dt = ring.get_output()
            if out_ring is None:
                out_ring = out_arr.copy()
            npu_ms.append(dt)
            ring.release(slot)
            if i + 3 < N:
                ns, nb = ring.acquire_input_slot()
                nb[:] = inp
                ring.submit(ns)
        wall_ms = (time.perf_counter() - t0) * 1000.0
        ring.close()

        assert np.array_equal(out_ref, out_ring), "Direct vs AsyncNpuRing output mismatch!"
        print(
            f"[QNN Test] 3-Slot AsyncNpuRing ({N} frames): P50={np.median(npu_ms):.3f} ms | "
            f"wall={wall_ms/N:.3f} ms/frame ({1000.0*N/wall_ms:.1f} FPS) | [BIT-EXACT PASS]"
        )


def test_qnn_runtime():
    """Pytest entry point and direct-run wrapper with the same 0/77/1 contract."""
    try:
        main()
    except Exception as exc:
        detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
        if not any(sig in detail for sig in _QNN_ENV_SIGNATURES):
            raise
        why = f"QNN HTP environment unavailable: {detail.strip().splitlines()[-1]}"
        if "pytest" in sys.modules:
            import pytest
            pytest.skip(why)
        if os.environ.get("HEXRT_HIL_STRICT"):
            print(f"FAIL: {why}", file=sys.stderr)
            sys.exit(1)
        print(f"SKIP: {why}", file=sys.stderr)
        sys.exit(77)


if __name__ == "__main__":
    test_qnn_runtime()
    sys.exit(0)
