#!/usr/bin/env python3
"""
hex-bank-run — Snapdragon X CDSP SMMU Big-Bank Launcher (Automatic compute-cb Slot Selector)

Problem solved:
  On Qualcomm Snapdragon X (X1P-42-100 / X1E) Linux kernels, the FastRPC driver allocates
  compute-cb SMMU context banks linearly (Slot 0, Slot 1, Slot 2, ...). Early slots have small
  or fragmented IOVA apertures (64-512 MiB), causing `fastrpc_mmap failed error 0x1` for
  1B-35B LLMs even though Slots 3..11 each have 2-3 GiB of contiguous IOVA free!

Solution:
  Probes CDSP slots via libhexrt_core; any slot that fails a target contiguous IOVA probe
  (default 512 MiB) is temporarily held open by a lightweight forked holder while the target
  process launches onto the clean multi-GiB slots, then holders exit automatically once the
  target exits (or completes init).
"""
from __future__ import annotations

import argparse
import ctypes
import os
import signal
import subprocess
import sys
import time


class _Buf(ctypes.Structure):
    _fields_ = [
        ("dmabuf_fd", ctypes.c_int),
        ("cpu_ptr", ctypes.c_void_p),
        ("size", ctypes.c_size_t),
        ("owns_fd", ctypes.c_bool),
        ("mapped_cdsp", ctypes.c_bool),
        ("mapped_domain", ctypes.c_int),
    ]


class _Sess(ctypes.Structure):
    _fields_ = [
        ("domain_id", ctypes.c_int),
        ("unsigned_pd", ctypes.c_bool),
        ("handle", ctypes.c_uint64),
        ("active", ctypes.c_bool),
    ]


class CdspBigBankGuard:
    """Context manager that holds any fragmented/small (<min_iova_mb) CDSP compute-cb slots
    so child processes immediately receive clean multi-GiB SMMU banks."""

    def __init__(self, min_iova_mb: int = 512, max_skip: int = 5):
        self.min_iova_mb = min_iova_mb
        self.max_skip = max_skip
        self.holders: list[tuple[int, int]] = []  # (pid, close_pipe_wfd)
        self.skipped_slots = 0

    def __enter__(self):
        for idx in range(self.max_skip):
            r_status, w_status = os.pipe()
            r_hold, w_hold = os.pipe()
            pid = os.fork()
            if pid == 0:
                os.close(r_status)
                os.close(w_hold)
                try:
                    lib = ctypes.CDLL("/opt/hexrt/build/libhexrt_core.so")
                    os.environ["ADSP_LIBRARY_PATH"] = "/usr/share/fastrpc_test/v68;/usr/lib/dsp/cdsp;/usr/lib/rfsa/adsp"
                    s = _Sess()
                    # Use libcalculator_skel.so (0 VTCM, 0 HVX, 0 HMX) so holders NEVER block VTCM!
                    rc = lib.hexrt_cdsp_open(
                        ctypes.byref(s),
                        b"file:///libcalculator_skel.so?calculator_skel_handle_invoke&_modver=1.0&_idlver=1.2.3&_dom=cdsp",
                        True,
                    )
                    ok = False
                    if rc == 0:
                        b = _Buf()
                        if lib.hexrt_buf_alloc(ctypes.byref(b), self.min_iova_mb * 1024 * 1024) == 0:
                            ok = lib.hexrt_buf_map_cdsp(ctypes.byref(b), 3) == 0
                            lib.hexrt_buf_free(ctypes.byref(b))
                    os.write(w_status, b"G" if ok else b"S")
                    os.close(w_status)
                    if ok:
                        # Good multi-GiB slot! Release it IMMEDIATELY so the target process gets it!
                        if rc == 0:
                            lib.hexrt_cdsp_close(ctypes.byref(s))
                        os.close(r_hold)
                        os._exit(0)
                    else:
                        # Small/fragmented slot: hold open until parent closes w_hold!
                        os.read(r_hold, 1)
                        os.close(r_hold)
                        if rc == 0:
                            lib.hexrt_cdsp_close(ctypes.byref(s))
                        os._exit(0)
                except Exception:
                    try:
                        os.write(w_status, b"E")
                    except Exception:
                        pass
                    os._exit(1)

            os.close(w_status)
            os.close(r_hold)
            tag = os.read(r_status, 1)
            os.close(r_status)
            if tag == b"G":
                os.close(w_hold)
                os.waitpid(pid, 0)
                break
            elif tag == b"S":
                self.holders.append((pid, w_hold))
                self.skipped_slots += 1
            else:
                os.close(w_hold)
                os.waitpid(pid, 0)
                break
        return self

    def __exit__(self, exc_type, exc, tb):
        for pid, w_hold in self.holders:
            try:
                os.write(w_hold, b"x")
                os.close(w_hold)
            except Exception:
                pass
        for pid, _ in self.holders:
            try:
                os.waitpid(pid, 0)
            except Exception:
                pass
        self.holders.clear()


def main():
    ap = argparse.ArgumentParser(description="hex-bank-run: Launch command on clean multi-GiB Hexagon CDSP banks")
    ap.add_argument("--min-mb", type=int, default=512, help="Minimum contiguous IOVA MiB required per bank")
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd and args.cmd[0] == "--" else args.cmd
    if not cmd:
        ap.error("Provide a command after --")
    with CdspBigBankGuard(min_iova_mb=args.min_mb) as g:
        if g.skipped_slots:
            print(f"[hex-bank-run] Bypassed {g.skipped_slots} small/fragmented CDSP bank(s) (<{args.min_mb} MiB) -> clean multi-GiB bank ready!", file=sys.stderr, flush=True)
        proc = subprocess.Popen(cmd)
        def _fwd(signum, _frame):
            if proc.poll() is None:
                proc.send_signal(signum)
        signal.signal(signal.SIGTERM, _fwd)
        signal.signal(signal.SIGINT, _fwd)
        sys.exit(proc.wait())


if __name__ == "__main__":
    main()
