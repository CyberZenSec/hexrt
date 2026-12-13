#!/usr/bin/env python3
"""hex-router-proxy — expose the model router on loopback for Omarchy voice.

Omarchy's voice brain only accepts ``http://127.0.0.1:<port>`` endpoints
(``_is_safe_local_endpoint``).  The GPU model router is reached over Tailscale
at ``router.example.ts.net``.  This tiny streaming reverse proxy
bridges the two and injects the router API key, so the voice brain can use
``fast-local`` exactly like a local llama.cpp server.

    voice brain  --HTTP-->  127.0.0.1:8081/v1/chat/completions
                         --HTTP-->  <tailnet>/bili/http://192.168.1.40:4000/v1/chat/completions

Streaming (SSE) is relayed chunk-by-chunk; nothing is buffered.
"""
from __future__ import annotations

import http.client
import json
import os
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

# Reach the router over Tailscale by default (works at home and away), with the
# local Qwen on HTP as a last resort if the tailnet is down.  The direct LAN URL
# is still available explicitly via HEX_ROUTER_UPSTREAMS if wanted.
LAN = "http://192.168.1.40:4000"
TAILSCALE = "https://router.example.ts.net:8787/bili/http://192.168.1.40:4000"
LOCAL = "http://127.0.0.1:8080"

UPSTREAMS = [
    u.strip()
    for u in os.environ.get(
        "HEX_ROUTER_UPSTREAMS", ",".join((TAILSCALE, LOCAL))
    ).split(",")
    if u.strip()
]
KEY_FILE = Path(
    os.environ.get(
        "HEX_ROUTER_KEY_FILE",
        str(Path.home() / ".config" / "opencode" / "secrets" / "router-api-key"),
    )
)
HOST = os.environ.get("HEX_ROUTER_PROXY_HOST", "127.0.0.1")
PORT = int(os.environ.get("HEX_ROUTER_PROXY_PORT", "8081"))
READ_TIMEOUT = float(os.environ.get("HEX_ROUTER_READ_TIMEOUT", "180"))
STICKY_TTL = float(os.environ.get("HEX_ROUTER_STICKY_TTL", "300"))

HOP_BY_HOP = {
    "connection",
    "keep-alive",
    "proxy-authenticate",
    "proxy-authorization",
    "te",
    "trailers",
    "transfer-encoding",
    "upgrade",
    "host",
    "content-length",
    "authorization",
}


def _read_key() -> str:
    try:
        return KEY_FILE.read_text().strip()
    except OSError:
        return ""


KEY = _read_key()


def _parse(base: str):
    parts = urlsplit(base)
    https = parts.scheme == "https"
    host = parts.hostname or "127.0.0.1"
    # A dead private-LAN peer should fail fast; Tailscale/public gets normal time.
    if host.startswith(("192.168.", "10.", "172.")):
        connect = float(os.environ.get("HEX_ROUTER_LAN_CONNECT_TIMEOUT", "0.7"))
    else:
        connect = float(os.environ.get("HEX_ROUTER_CONNECT_TIMEOUT", "4.0"))
    return {
        "https": https,
        "host": host,
        "port": parts.port or (443 if https else 80),
        "prefix": parts.path.rstrip("/"),
        "base": base,
        "connect": connect,
    }


TARGETS = [_parse(u) for u in UPSTREAMS]

# Stick to the last working upstream for a while, so roaming (home LAN -> cafe)
# costs one failed probe instead of a timeout on every utterance.
import threading
import time as _time

_stick_lock = threading.Lock()
_stick_base: str | None = None
_stick_until = 0.0


def _ordered_targets() -> list[dict]:
    with _stick_lock:
        preferred = _stick_base if _time.monotonic() < _stick_until else None
    if not preferred:
        return list(TARGETS)
    first = [t for t in TARGETS if t["base"] == preferred]
    return first + [t for t in TARGETS if t["base"] != preferred]


def _mark_working(target: dict) -> None:
    global _stick_base, _stick_until
    with _stick_lock:
        _stick_base = target["base"]
        _stick_until = _time.monotonic() + STICKY_TTL


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "hex-router-proxy/1.0"

    def log_message(self, fmt: str, *args) -> None:  # quieter than default
        if os.environ.get("HEX_ROUTER_PROXY_DEBUG"):
            sys.stderr.write("hex-router-proxy: " + (fmt % args) + "\n")

    def _upstream_path(self, target: dict) -> str:
        # /v1/chat/completions -> <prefix>/v1/chat/completions
        path = self.path
        if not path.startswith("/"):
            path = "/" + path
        return f"{target['prefix']}{path}"

    def _open(self, target: dict, method: str, body: bytes | None, headers: dict[str, str]):
        cls = http.client.HTTPSConnection if target["https"] else http.client.HTTPConnection
        conn = cls(target["host"], target["port"], timeout=target["connect"])
        conn.connect()
        conn.sock.settimeout(READ_TIMEOUT)
        out_headers = {
            k: v for k, v in headers.items() if k.lower() not in HOP_BY_HOP
        }
        out_headers["Host"] = (
            target["host"] if target["port"] in (80, 443) else f"{target['host']}:{target['port']}"
        )
        if KEY:
            out_headers["Authorization"] = f"Bearer {KEY}"
        out_headers["Connection"] = "close"
        conn.request(method, self._upstream_path(target), body=body, headers=out_headers)
        return conn, conn.getresponse()

    def _relay(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = self.rfile.read(length) if length else None
        headers = {k: v for k, v in self.headers.items()}

        conn = resp = None
        last_exc: Exception | None = None
        # Try Tailscale -> local qwen, starting with whichever worked last.
        targets = _ordered_targets()
        for idx, target in enumerate(targets):
            try:
                conn, resp = self._open(target, self.command, body, headers)
            except Exception as exc:
                last_exc = exc
                continue
            if resp.status >= 500 and idx + 1 < len(targets):
                try:
                    resp.read()
                    conn.close()
                except Exception:
                    pass
                last_exc = RuntimeError(f"upstream {target['base']} returned {resp.status}")
                continue
            _mark_working(target)
            break

        if conn is None or resp is None:
            msg = json.dumps(
                {"error": {"message": f"hex-router-proxy: {last_exc}", "type": "proxy_error"}}
            )
            self.send_response(502)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(msg.encode())))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(msg.encode())
            self.close_connection = True
            return

        try:
            self.send_response(resp.status)
            self.send_header("X-Hex-Upstream", target["base"])
            for k, v in resp.getheaders():
                if k.lower() in HOP_BY_HOP:
                    continue
                self.send_header(k, v)
            self.send_header("Connection", "close")
            self.end_headers()

            # Stream the body as it arrives. This is what makes SSE feel instant.
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            try:
                conn.close()
            except Exception:
                pass
            self.close_connection = True

    def do_GET(self) -> None:  # noqa: N802
        self._relay()

    def do_POST(self) -> None:  # noqa: N802
        self._relay()

    def do_HEAD(self) -> None:  # noqa: N802
        self._relay()

    def do_DELETE(self) -> None:  # noqa: N802
        self._relay()

    def do_OPTIONS(self) -> None:  # noqa: N802
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.send_header("Content-Length", "0")
        self.end_headers()


def main() -> int:
    if not KEY:
        print(f"[hex-router-proxy] warning: no router key at {KEY_FILE}", file=sys.stderr)
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    srv.daemon_threads = True
    chain = " -> ".join(t["base"] for t in TARGETS)
    print(f"[hex-router-proxy] {HOST}:{PORT} -> {chain}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
