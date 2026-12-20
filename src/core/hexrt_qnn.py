#!/usr/bin/env python3
"""
hexrt.qnn — Reusable Linux aarch64 Qualcomm QNN HTP v73 Runtime Engine.

Provides:
  - Automatic QNNExecutionProvider registration with strict zero-CPU-fallback proof
  - SHA-256-keyed persistent QNN context binary caching (<100 ms warm load)
  - 3-slot pre-bound async IoBinding pipeline (overlapping Decode/Pack || HTP NPU || Present)
  - Helper to re-exec under libhexrt_qnn_fix.so + ADSP_LIBRARY_PATH if not already active
"""
from __future__ import annotations

import hashlib
import os
import queue
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import numpy as np


HEXRT_ROOT = Path(__file__).resolve().parents[2]
QNN_FIX_SO = HEXRT_ROOT / "build" / "libhexrt_qnn_fix.so"
DEFAULT_CACHE_DIR = HEXRT_ROOT / "build" / "qnn_cache"


def ensure_qnn_env(reexec: bool = True) -> Path:
    """Ensure LD_PRELOAD, LD_LIBRARY_PATH, ADSP_LIBRARY_PATH, and DSPQUEUE_QUEUE_MONITOR
    are configured BEFORE libQnnHtp.so / libcdsprpc.so load."""
    import onnxruntime_qnn as qnn_ep

    qnn_dir = Path(qnn_ep.__file__).resolve().parent
    need_reexec = False

    if QNN_FIX_SO.exists() and str(QNN_FIX_SO) not in os.environ.get("LD_PRELOAD", ""):
        os.environ["LD_PRELOAD"] = (
            f"{QNN_FIX_SO}:{os.environ['LD_PRELOAD']}"
            if os.environ.get("LD_PRELOAD")
            else str(QNN_FIX_SO)
        )
        need_reexec = True

    if str(qnn_dir) not in os.environ.get("LD_LIBRARY_PATH", ""):
        os.environ["LD_LIBRARY_PATH"] = (
            f"{qnn_dir}:{os.environ['LD_LIBRARY_PATH']}"
            if os.environ.get("LD_LIBRARY_PATH")
            else str(qnn_dir)
        )
        need_reexec = True

    want_adsp = f"{qnn_dir};/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp"
    if str(qnn_dir) not in os.environ.get("ADSP_LIBRARY_PATH", ""):
        os.environ["ADSP_LIBRARY_PATH"] = want_adsp
        need_reexec = True

    if os.environ.get("DSPQUEUE_QUEUE_MONITOR") != "2":
        os.environ["DSPQUEUE_QUEUE_MONITOR"] = "2"
        need_reexec = True

    if need_reexec and reexec:
        os.execv(sys.executable, [sys.executable, *sys.argv])

    return qnn_dir


class QnnHtpSession:
    """Strict 100% Hexagon HTP v73 ONNX Runtime session with context caching & 3-slot IoBinding."""

    _registered = False
    _env_ready = False

    def __init__(
        self,
        model_path: str | Path,
        perf_mode: str = "burst",
        vtcm_mb: int = 8,
        opt_mode: int = 3,
        strict_npu: bool = True,
        cache_dir: str | Path = DEFAULT_CACHE_DIR,
        slots: int = 3,
        use_context_cache: bool = True,
    ):
        # QNN resolves the HTP skel through ADSP_LIBRARY_PATH. Set it before
        # loading the EP; re-exec is intentionally disabled for library use.
        if not QnnHtpSession._env_ready:
            ensure_qnn_env(reexec=False)
            QnnHtpSession._env_ready = True

        import onnxruntime as ort
        import onnxruntime_qnn as qnn_ep

        if not QnnHtpSession._registered:
            ort.register_execution_provider_library("QNNExecutionProvider", qnn_ep.get_library_path())
            QnnHtpSession._registered = True

        npu_devs = [d for d in ort.get_ep_devices() if d.ep_name == "QNNExecutionProvider"]
        if not npu_devs:
            raise RuntimeError("No Qualcomm QNNExecutionProvider NPU device detected")

        self.model_path = Path(model_path)
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Compute deterministic SHA-256 key over model bytes + HTP config
        h = hashlib.sha256()
        h.update(self.model_path.read_bytes())
        h.update(f"htp_v73:vtcm={vtcm_mb}:opt={opt_mode}".encode())
        self.ctx_cache_path = self.cache_dir / f"{self.model_path.stem}_{h.hexdigest()[:12]}_ctx.onnx"
        self.used_ctx_cache = False

        opts = {
            "backend_type": "htp",
            "htp_performance_mode": perf_mode,
            "vtcm_mb": str(vtcm_mb),
            "htp_graph_finalization_optimization_mode": str(opt_mode),
        }
        if perf_mode in ("burst", "high_performance", "sustained_high_performance"):
            opts["rpc_control_latency"] = "10"

        def make_so(enable_ctx_dump: bool) -> ort.SessionOptions:
            so = ort.SessionOptions()
            so.log_severity_level = 3
            so.intra_op_num_threads = 1
            so.inter_op_num_threads = 1
            if strict_npu:
                so.add_session_config_entry("session.disable_cpu_ep_fallback", "1")
            if enable_ctx_dump and use_context_cache:
                so.add_session_config_entry("ep.context_enable", "1")
                so.add_session_config_entry("ep.context_embed_mode", "1")
                so.add_session_config_entry("ep.context_file_path", str(self.ctx_cache_path))
            so.add_provider_for_devices(npu_devs, opts)
            return so

        t0 = time.perf_counter()
        if use_context_cache and self.ctx_cache_path.exists() and self.ctx_cache_path.stat().st_size > 1024:
            try:
                self.sess = ort.InferenceSession(str(self.ctx_cache_path), sess_options=make_so(False))
                self.used_ctx_cache = True
            except Exception:
                self.ctx_cache_path.unlink(missing_ok=True)
                self.sess = ort.InferenceSession(str(self.model_path), sess_options=make_so(True))
        elif use_context_cache:
            try:
                self.sess = ort.InferenceSession(str(self.model_path), sess_options=make_so(True))
            except Exception:
                self.ctx_cache_path.unlink(missing_ok=True)
                self.sess = ort.InferenceSession(str(self.model_path), sess_options=make_so(False))
        else:
            self.sess = ort.InferenceSession(str(self.model_path), sess_options=make_so(False))
        self.load_ms = (time.perf_counter() - t0) * 1000.0

        self.input_meta = self.sess.get_inputs()
        self.output_meta = self.sess.get_outputs()
        self.slots = slots
        self._slot_ios = []
        self._slot_in_bufs = []
        self._slot_out_bufs = []
        self._init_ring_slots()

    @staticmethod
    def _ort_to_np_dtype(t: str):
        return {
            "tensor(uint8)": np.uint8,
            "tensor(int8)": np.int8,
            "tensor(float16)": np.float16,
            "tensor(float)": np.float32,
            "tensor(int32)": np.int32,
            "tensor(int64)": np.int64,
        }[t]

    def _init_ring_slots(self):
        for _ in range(self.slots):
            io = self.sess.io_binding()
            in_map = {}
            out_map = {}
            for inp in self.input_meta:
                dt = self._ort_to_np_dtype(inp.type)
                arr = np.zeros(tuple(inp.shape), dtype=dt)
                io.bind_cpu_input(inp.name, arr)
                in_map[inp.name] = arr
            for out in self.output_meta:
                dt = self._ort_to_np_dtype(out.type)
                arr = np.empty(tuple(out.shape), dtype=dt)
                io.bind_output(out.name, "cpu", 0, dt, arr.shape, arr.ctypes.data)
                out_map[out.name] = arr
            self._slot_ios.append(io)
            self._slot_in_bufs.append(in_map)
            self._slot_out_bufs.append(out_map)

    def run_slot(self, slot_idx: int) -> dict[str, np.ndarray]:
        self.sess.run_with_iobinding(self._slot_ios[slot_idx])
        return self._slot_out_bufs[slot_idx]

    def input_buf(self, slot_idx: int, name: Optional[str] = None) -> np.ndarray:
        if name is None:
            name = self.input_meta[0].name
        return self._slot_in_bufs[slot_idx][name]

    def output_buf(self, slot_idx: int, name: Optional[str] = None) -> np.ndarray:
        if name is None:
            name = self.output_meta[0].name
        return self._slot_out_bufs[slot_idx][name]


class AsyncNpuRing:
    """3-slot overlapped Producer (Decode/Pack) || Dedicated Hexagon HTP Worker || Consumer (Present)."""

    def __init__(self, session: QnnHtpSession):
        self.session = session
        self.free_q: queue.Queue[int] = queue.Queue()
        self.npu_q: queue.Queue[Optional[int]] = queue.Queue()
        self.done_q: queue.Queue[Optional[tuple[int, float]]] = queue.Queue()
        for i in range(session.slots):
            self.free_q.put(i)
        self._worker = threading.Thread(target=self._run, name="hexrt-htp-worker", daemon=True)
        self._worker.start()

    def _run(self):
        while True:
            slot = self.npu_q.get()
            if slot is None:
                self.done_q.put(None)
                return
            t0 = time.perf_counter()
            self.session.run_slot(slot)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            self.done_q.put((slot, dt_ms))

    def acquire_input_slot(self) -> tuple[int, np.ndarray]:
        slot = self.free_q.get()
        return slot, self.session.input_buf(slot)

    def submit(self, slot: int):
        self.npu_q.put(slot)

    def get_output(self) -> Optional[tuple[int, np.ndarray, float]]:
        item = self.done_q.get()
        if item is None:
            return None
        slot, dt_ms = item
        return slot, self.session.output_buf(slot), dt_ms

    def release(self, slot: int):
        self.free_q.put(slot)

    def close(self):
        self.npu_q.put(None)
        self._worker.join(timeout=5.0)
