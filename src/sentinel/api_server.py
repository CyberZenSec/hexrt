#!/usr/bin/env python3
"""
api_server.py — SO_PEERCRED-authenticated local Unix domain socket scoring API for hex-sentinel.

Shares the live `hex-sentinel.service` daemon's already-warm Hexagon HTP v73 INT8 sessions
across CLI tools, Omarchy bar plugins, and coding-agent guardrails with:
  - ZERO extra Qualcomm FastRPC CDSP user-PD slots (avoids the 4-PD hardware limit on X1E)
  - Sub-millisecond HTP scoring latency (~0.17–0.35 ms) with zero cold-start overhead
  - Strict owner-only permissions (0600) + Linux SO_PEERCRED UID enforcement (owner or root)
  - Bounded request size (128 KiB), per-client timeout, and keep-alive NDJSON pipelining
"""
from __future__ import annotations

import concurrent.futures
import json
import os
import socket
import stat
import struct
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

MAX_REQUEST_BYTES = 131_072  # 128 KiB safety cap per NDJSON request line
CLIENT_TIMEOUT_S = 2.0
MAX_REQUESTS_PER_CONN = 256
API_SOCK_FILENAME = "hex-sentinel-api.sock"

_UCRED_FMT = "3i"
_UCRED_SIZE = struct.calcsize(_UCRED_FMT)


def default_api_sock_path(state_dir: Optional[Path] = None) -> Path:
    """Resolve the canonical local Unix API socket path consistently across systemd & shells."""
    env_override = (os.environ.get("HEX_SENTINEL_API_SOCK") or "").strip()
    if env_override:
        return Path(env_override)

    xdg = (os.environ.get("XDG_RUNTIME_DIR") or "").strip()
    if xdg:
        xdg_p = Path(xdg)
        if xdg_p.is_dir() and os.access(xdg_p, os.W_OK | os.X_OK):
            return xdg_p / API_SOCK_FILENAME

    run_user = Path(f"/run/user/{os.getuid()}")
    if run_user.is_dir() and os.access(run_user, os.W_OK | os.X_OK):
        return run_user / API_SOCK_FILENAME

    sd = state_dir if state_dir is not None else (Path.home() / ".cache" / "hexrt")
    return sd / API_SOCK_FILENAME


def get_peer_cred(conn: socket.socket) -> tuple[int, int, int]:
    """Return Linux SO_PEERCRED (pid, uid, gid) for an accepted AF_UNIX connection."""
    so_peercred = getattr(socket, "SO_PEERCRED", 17)
    raw = conn.getsockopt(socket.SOL_SOCKET, so_peercred, _UCRED_SIZE)
    pid, uid, gid = struct.unpack(_UCRED_FMT, raw)
    return int(pid), int(uid), int(gid)


def is_peer_uid_allowed(peer_uid: int, allowed_uid: Optional[int] = None) -> bool:
    """Allow only the daemon's owning UID or root (UID 0)."""
    target_uid = os.getuid() if allowed_uid is None else int(allowed_uid)
    return peer_uid == target_uid or peer_uid == 0


def _read_ndjson_line(conn: socket.socket, buf: bytearray, max_bytes: int = MAX_REQUEST_BYTES) -> tuple[Optional[bytes], bool]:
    """
    Read one newline-terminated line from `conn` using `buf` as persistent carry-over.
    Returns (line_bytes_without_nl, too_large). Returns (None, False) cleanly on EOF.
    """
    while True:
        nl = buf.find(b"\n")
        if nl >= 0:
            if nl > max_bytes:
                del buf[: nl + 1]
                return None, True
            line = bytes(buf[:nl])
            del buf[: nl + 1]
            return line, False
        if len(buf) > max_bytes:
            buf.clear()
            return None, True
        chunk = conn.recv(65536)
        if not chunk:
            if not buf:
                return None, False
            if len(buf) > max_bytes:
                buf.clear()
                return None, True
            line = bytes(buf)
            buf.clear()
            return line, False
        buf.extend(chunk)


class SentinelApiServer:
    """
    Background AF_UNIX NDJSON server embedded in `hex-sentinel watch`.

    Delegates each parsed request dict to `handler(req: dict) -> dict` on a bounded
    worker thread pool so multiple local clients can share the warm HTP engine safely.
    """

    def __init__(
        self,
        handler: Callable[[dict[str, Any]], dict[str, Any]],
        sock_path: Optional[Path] = None,
        *,
        allowed_uid: Optional[int] = None,
        max_workers: int = 4,
        client_timeout_s: float = CLIENT_TIMEOUT_S,
        max_request_bytes: int = MAX_REQUEST_BYTES,
    ):
        self.handler = handler
        self.sock_path = Path(sock_path) if sock_path is not None else default_api_sock_path()
        self.allowed_uid = os.getuid() if allowed_uid is None else int(allowed_uid)
        self.max_workers = max(1, int(max_workers))
        self.client_timeout_s = float(client_timeout_s)
        self.max_request_bytes = int(max_request_bytes)

        self._srv: Optional[socket.socket] = None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._pool: Optional[concurrent.futures.ThreadPoolExecutor] = None
        self._started_at = 0.0
        self._requests_served = 0
        self._stats_lock = threading.Lock()
        self._bound = False

    @property
    def requests_served(self) -> int:
        with self._stats_lock:
            return self._requests_served

    @property
    def uptime_s(self) -> float:
        if self._started_at <= 0.0:
            return 0.0
        return max(0.0, time.time() - self._started_at)

    def start(self) -> Path:
        """Bind the AF_UNIX socket (0600) and start the background accept loop."""
        self.sock_path.parent.mkdir(parents=True, exist_ok=True)
        # Clean up stale socket file if present
        if self.sock_path.exists() or self.sock_path.is_symlink():
            try:
                st = os.lstat(self.sock_path)
                if stat.S_ISSOCK(st.st_mode):
                    self.sock_path.unlink(missing_ok=True)
                else:
                    raise OSError(f"Refusing to overwrite non-socket path: {self.sock_path}")
            except FileNotFoundError:
                pass

        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            old_umask = os.umask(0o177)
            try:
                srv.bind(str(self.sock_path))
            finally:
                os.umask(old_umask)
            os.chmod(self.sock_path, 0o600)
            srv.listen(32)
            srv.settimeout(0.5)
        except Exception:
            srv.close()
            raise

        self._srv = srv
        self._bound = True
        self._stop.clear()
        self._started_at = time.time()
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self.max_workers,
            thread_name_prefix="hex-api",
        )
        self._thread = threading.Thread(target=self._accept_loop, name="hex-api-accept", daemon=True)
        self._thread.start()
        return self.sock_path

    def _accept_loop(self) -> None:
        assert self._srv is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            pool = self._pool
            if pool is None or self._stop.is_set():
                try:
                    conn.close()
                except OSError:
                    pass
                break
            try:
                pool.submit(self._handle_conn, conn)
            except RuntimeError:
                try:
                    conn.close()
                except OSError:
                    pass

    def _handle_conn(self, conn: socket.socket) -> None:
        try:
            conn.settimeout(self.client_timeout_s)
            try:
                peer_pid, peer_uid, _ = get_peer_cred(conn)
            except OSError:
                return
            if not is_peer_uid_allowed(peer_uid, self.allowed_uid):
                return

            buf = bytearray()
            for _ in range(MAX_REQUESTS_PER_CONN):
                try:
                    line, too_large = _read_ndjson_line(conn, buf, self.max_request_bytes)
                except (socket.timeout, OSError):
                    break
                if too_large:
                    self._send_json(conn, {"ok": False, "error": "request_too_large"})
                    break
                if line is None:
                    break
                if not line.strip():
                    continue
                try:
                    req = json.loads(line.decode("utf-8", errors="strict"))
                except Exception:
                    self._send_json(conn, {"ok": False, "error": "invalid_json"})
                    continue
                if not isinstance(req, dict):
                    self._send_json(conn, {"ok": False, "error": "request_must_be_object"})
                    continue

                req["_peer_pid"] = peer_pid
                req["_peer_uid"] = peer_uid
                try:
                    resp = self.handler(req)
                    if not isinstance(resp, dict):
                        resp = {"ok": False, "error": "invalid_handler_response"}
                except Exception as exc:
                    resp = {"ok": False, "error": f"handler_error:{exc.__class__.__name__}:{str(exc)[:160]}"}

                with self._stats_lock:
                    self._requests_served += 1

                if not self._send_json(conn, resp):
                    break
        finally:
            try:
                conn.close()
            except OSError:
                pass

    @staticmethod
    def _send_json(conn: socket.socket, payload: dict[str, Any]) -> bool:
        try:
            wire = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
            conn.sendall(wire)
            return True
        except OSError:
            return False

    def stop(self) -> None:
        """Stop the accept loop, shut down workers, and unlink the socket file."""
        self._stop.set()
        if self._srv is not None:
            try:
                self._srv.close()
            except OSError:
                pass
            self._srv = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._pool is not None:
            self._pool.shutdown(wait=True, cancel_futures=True)
            self._pool = None
        if self._bound:
            try:
                self.sock_path.unlink(missing_ok=True)
            except OSError:
                pass
            self._bound = False


class SentinelApiClient:
    """
    Zero-dependency, zero-CDSP-slot Unix socket client for the live hex-sentinel daemon.

    Supports both one-shot calls (`request(...)`) and persistent keep-alive context manager
    sessions (`with SentinelApiClient() as cli: ...`) for batch scans.
    """

    def __init__(self, sock_path: Optional[Path] = None, timeout_s: float = 2.0):
        self.sock_path = Path(sock_path) if sock_path is not None else default_api_sock_path()
        self.timeout_s = float(timeout_s)
        self._conn: Optional[socket.socket] = None
        self._buf = bytearray()

    def connect(self) -> bool:
        if self._conn is not None:
            return True
        if not self.sock_path.exists():
            return False
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout_s)
        try:
            s.connect(str(self.sock_path))
            self._conn = s
            self._buf.clear()
            return True
        except OSError:
            s.close()
            return False

    def close(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
            self._conn = None
        self._buf.clear()

    def __enter__(self) -> "SentinelApiClient":
        self.connect()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    def request(self, payload: dict[str, Any]) -> Optional[dict[str, Any]]:
        """Send one JSON request and return the parsed dict response, or None if daemon unavailable."""
        ephemeral = self._conn is None
        if ephemeral and not self.connect():
            return None
        assert self._conn is not None
        try:
            wire = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
            self._conn.sendall(wire)
            line, too_large = _read_ndjson_line(self._conn, self._buf, max_bytes=4 * MAX_REQUEST_BYTES)
            if too_large or line is None:
                self.close()
                return None
            obj = json.loads(line.decode("utf-8", errors="ignore"))
            return obj if isinstance(obj, dict) else None
        except (OSError, ValueError):
            self.close()
            return None
        finally:
            if ephemeral:
                self.close()

    def ping(self) -> Optional[dict[str, Any]]:
        return self.request({"op": "ping"})

    def status(self) -> Optional[dict[str, Any]]:
        return self.request({"op": "status"})

    def scan_semantic(self, text: str, context: str = "") -> Optional[dict[str, Any]]:
        return self.request({"op": "scan-semantic", "text": text, "context": context})

    def scan_text(self, text: str) -> Optional[dict[str, Any]]:
        return self.request({"op": "scan-text", "text": text})

    def scan_net(
        self,
        domain: str,
        port: int = 443,
        cv: float = 1.0,
        bytes_out: int = 1000,
        bytes_in: int = 5000,
        rate: float = 0.1,
    ) -> Optional[dict[str, Any]]:
        return self.request({
            "op": "scan-net",
            "domain": domain,
            "port": int(port),
            "cv": float(cv),
            "bytes_out": int(bytes_out),
            "bytes_in": int(bytes_in),
            "rate": float(rate),
        })

    def scan_file(self, path: Path | str) -> Optional[dict[str, Any]]:
        return self.request({"op": "scan-file", "path": str(Path(path).expanduser().resolve())})

    def scan_proc_live(self) -> Optional[dict[str, Any]]:
        return self.request({"op": "scan-proc", "live": True})

    def scan_proc_event(
        self,
        cmdline: str,
        comm: str = "",
        exe: str = "",
        parent_comm: str = "",
        *,
        pid: int = 0,
        ppid: int = 0,
        uid: int = -1,
        is_memfd: bool = False,
        is_deleted: bool = False,
        is_tmp_exec: bool = False,
        cred_access_count: int = 0,
    ) -> Optional[dict[str, Any]]:
        return self.request({
            "op": "scan-proc",
            "live": False,
            "pid": int(pid),
            "ppid": int(ppid),
            "uid": int(uid),
            "comm": comm,
            "parent_comm": parent_comm,
            "exe": exe,
            "cmdline": cmdline,
            "is_memfd": bool(is_memfd),
            "is_deleted": bool(is_deleted),
            "is_tmp_exec": bool(is_tmp_exec),
            "cred_access_count": int(cred_access_count),
        })
