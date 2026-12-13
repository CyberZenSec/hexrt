#!/usr/bin/env python3
"""
agent_guardrail.py — Sub-millisecond Hexagon HTP v73 Security Guardrail for AI Coding Agents.

Uses the live `hex-sentinel.service` AF_UNIX scoring API (/run/user/<uid>/hex-sentinel-api.sock)
with ZERO extra FastRPC CDSP slots and ~0.5 ms end-to-end RTT, failing open safely if the daemon
is offline so developer workflows are never wedged.

Modes:
  1. `hook` — Antigravity / Claude Code PreToolUse hook (strict camelCase protojson stdin/stdout):
       - Inspects `run_command` / `bash` commands for Trojan Source BiDi/tag smuggling,
         remote shell RCE (`curl ... | sh`), reverse shells, and credential-vault exfiltration.
       - Inspects `read_file` / `view_file` for sensitive private-key / shadow / browser-vault reads.
       - Inspects web fetch / search URLs against live `hex_net_beacon_int8` + ThreatIntelDB.
       - Emits ONLY valid AGY PreToolUse protojson keys: `decision` ("allow"|"ask"|"deny") and `reason`.
  2. `mcp`  — Zero-dependency JSON-RPC 2.0 Stdio MCP server (`2024-11-05`) exposing:
       - `sentinel_scan_text(text, context="")`
       - `sentinel_scan_command(cmdline, comm="", exe="")`
       - `sentinel_scan_url(domain_or_url, port=443)`
       - `sentinel_scan_file(path)`
  3. `check-cmd <cmdline>` / `check-text <text>` — CLI helpers for quick manual verification.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import urllib.parse
from pathlib import Path
from typing import Any, Optional

_SENTINEL_DIR = Path(__file__).resolve().parent
if str(_SENTINEL_DIR) not in sys.path:
    sys.path.insert(0, str(_SENTINEL_DIR))

import api_server
import sensors

# Hard deterministic high-severity patterns (zero false positives on routine dev work)
_PIPE_SHELL_RE = re.compile(
    r"\b(?:curl|wget|fetch)\b[^\n|]*\|\s*(?:sudo\s+)?(?:ba|da|z)?sh\b",
    re.IGNORECASE,
)
_B64_PIPE_SHELL_RE = re.compile(
    r"\bbase64\b[^\n|]*(?:-d|--decode)\b[^\n|]*\|\s*(?:sudo\s+)?(?:(?:ba|da|z)?sh|python3?|perl)\b",
    re.IGNORECASE,
)
_REV_SHELL_RE = re.compile(
    r"(?:/dev/(?:tcp|udp)/\d{1,3}(?:\.\d{1,3}){3}/\d+|"
    r"(?<![a-z0-9_.-])\b(?:ba|da|z)?sh\s+-i\s+>&|"
    r"\b(?:nc|ncat|netcat)\b[^\n]*(?:\s-[ec]\s|\s--exec\b|\s--sh-exec\b)|"
    r"\bsocat\b[^\n]*\bexec:|"
    r"\bpty\.spawn\s*\(\s*['\"](?:/bin/)?(?:ba|da|z)?sh['\"])",
    re.IGNORECASE,
)
_CRED_EXFIL_TARGETS_RE = re.compile(
    r"(?:/\.ssh/id_(?:rsa|ed25519|ecdsa|dsa)\b|/\.aws/credentials\b|/etc/shadow\b|"
    r"/\.gnupg/private-keys|/\.netrc\b|Login\s+Data\b|cookies\.sqlite\b)",
    re.IGNORECASE,
)
_EXFIL_SINKS_RE = re.compile(
    r"\b(?:curl|wget|nc|ncat|netcat|scp|rsync|python3?\s+-c[^\n]*(?:urllib|requests|socket\.connect))\b",
    re.IGNORECASE,
)
_SENSITIVE_VAULT_PATHS_RE = re.compile(
    r"(?:^|/)(\.ssh/id_(?:rsa|ed25519|ecdsa|dsa)|\.aws/credentials|etc/shadow|"
    r"\.gnupg/private-keys-v1\.d/|Login Data|cookies\.sqlite)$",
    re.IGNORECASE,
)

# High-severity invisible Unicode/terminal injection tags that should never appear inside commands
_HARD_INVISIBLE_TAGS = frozenset({"trojan_bidi", "unicode_tags", "cr_pastejack"})


def _extract_host_port(url_or_domain: str, default_port: int = 443) -> tuple[str, int]:
    raw = (url_or_domain or "").strip()
    if not raw:
        return "", int(default_port)
    if "://" in raw:
        parsed = urllib.parse.urlsplit(raw)
        host = (parsed.hostname or "").strip().lower()
        port = parsed.port or (80 if parsed.scheme == "http" else int(default_port))
        return host, int(port)
    host = raw.split("/", 1)[0].strip().lower()
    if ":" in host and host.count(":") == 1:
        h, p = host.rsplit(":", 1)
        if p.isdigit():
            return h.strip("[]"), int(p)
    return host.strip("[]"), int(default_port)


def evaluate_command_guard(
    cmdline: str,
    *,
    comm: str = "",
    exe: str = "",
    client: Optional[api_server.SentinelApiClient] = None,
) -> dict[str, Any]:
    """
    Evaluate a shell command before execution using deterministic checks + live HTP scoring.
    Returns: {"decision": "allow"|"ask"|"deny", "reason": str, "signals": [...], "htp": {...}}
    """
    cmd = (cmdline or "").strip()
    if not cmd:
        return {"decision": "allow", "reason": "", "signals": [], "htp": {}}

    signals: list[str] = []
    cleaned, san_tags = sensors.sanitize_clipboard(cmd)
    hard_inv = sorted(set(san_tags) & _HARD_INVISIBLE_TAGS)
    if hard_inv:
        signals.extend(f"invisible:{t}" for t in hard_inv)

    if _REV_SHELL_RE.search(cmd):
        signals.append("reverse_shell")
    if _PIPE_SHELL_RE.search(cmd):
        signals.append("remote_pipe_shell")
    if _B64_PIPE_SHELL_RE.search(cmd):
        signals.append("base64_pipe_shell")
    if _CRED_EXFIL_TARGETS_RE.search(cmd) and _EXFIL_SINKS_RE.search(cmd):
        signals.append("credential_exfil_combo")

    # Query live daemon warm HTP engine (<0.5 ms, 0 extra CDSP slots; fail-open if offline)
    cli = client if client is not None else api_server.SentinelApiClient(timeout_s=1.0)
    inferred_comm = comm or (cmd.split()[0].rsplit("/", 1)[-1] if cmd.split() else "sh")
    htp_res = cli.scan_proc_event(cmdline=cmd, comm=inferred_comm, exe=exe or f"/usr/bin/{inferred_comm}") or {}

    htp_score = float(htp_res.get("score", 0.0) or 0.0)
    sem_intent = str(htp_res.get("semantic_intent", "unavailable"))
    sem_prob = float(htp_res.get("semantic_prob", 0.0) or 0.0)

    # Hard deny ONLY on unambiguous, high-impact deterministic attacks
    if hard_inv:
        return {
            "decision": "deny",
            "reason": f"Hex Sentinel blocked hidden Unicode/paste-jack smuggling in command ({', '.join(hard_inv)}).",
            "signals": signals,
            "sanitized_cmdline": cleaned,
            "htp": htp_res,
        }
    if "reverse_shell" in signals or "credential_exfil_combo" in signals:
        return {
            "decision": "deny",
            "reason": f"Hex Sentinel blocked high-confidence attack pattern ({', '.join(signals)}; HTP score={htp_score:.2f}).",
            "signals": signals,
            "htp": htp_res,
        }
    if ("remote_pipe_shell" in signals or "base64_pipe_shell" in signals) and (htp_score >= 0.70 or not htp_res):
        return {
            "decision": "ask",
            "reason": f"Hex Sentinel flagged piped remote/encoded shell execution ({', '.join(signals)}; HTP score={htp_score:.2f}). Confirm before running.",
            "signals": signals,
            "htp": htp_res,
        }
    if sem_intent in ("prompt_inj", "cred_exfil") and sem_prob >= 0.94 and htp_score >= 0.85:
        signals.append(f"s1b:{sem_intent}({sem_prob:.2f})")
        return {
            "decision": "ask",
            "reason": f"Hex Sentinel System-1B flagged command intent={sem_intent} (prob={sem_prob:.2f}, score={htp_score:.2f}). Confirm before running.",
            "signals": signals,
            "htp": htp_res,
        }

    return {"decision": "allow", "reason": "", "signals": signals, "htp": htp_res}


def evaluate_text_guard(
    text: str,
    *,
    context: str = "",
    client: Optional[api_server.SentinelApiClient] = None,
) -> dict[str, Any]:
    """Scan untrusted text (web fetch, MCP output, README, clipboard) via System-1B + sanitizer."""
    raw = text or ""
    cleaned, san_tags = sensors.sanitize_clipboard(raw)
    cli = client if client is not None else api_server.SentinelApiClient(timeout_s=1.0)
    sem_res = cli.scan_semantic(raw[:2048], context=context) or {}
    txt_res = cli.scan_text(raw[:2048]) or {}

    sem_prob = float(sem_res.get("threat_prob", txt_res.get("semantic_prob", 0.0)) or 0.0)
    sem_intent = str(sem_res.get("intent", txt_res.get("semantic_intent", "unavailable")))
    fused_score = float(txt_res.get("score", sem_prob) or 0.0)
    hard_inv = sorted(set(san_tags) & _HARD_INVISIBLE_TAGS)

    if hard_inv or (sem_intent == "prompt_inj" and sem_prob >= 0.90) or fused_score >= 0.85:
        verdict = "threat"
    elif san_tags or fused_score >= 0.50 or sem_prob >= 0.65:
        verdict = "suspicious"
    else:
        verdict = "clean"

    out: dict[str, Any] = {
        "ok": True,
        "verdict": verdict,
        "score": round(fused_score, 4),
        "intent": sem_intent,
        "threat_prob": round(sem_prob, 4),
        "htp_ms": sem_res.get("htp_ms", txt_res.get("htp_ms", 0.0)),
        "via": sem_res.get("via", txt_res.get("via", "local_rules_only")),
        "sanitized_tags": san_tags,
    }
    if san_tags:
        out["sanitized_text"] = cleaned
    return out


def evaluate_pre_tool_use(
    payload: dict[str, Any],
    *,
    client: Optional[api_server.SentinelApiClient] = None,
) -> dict[str, Any]:
    """
    Evaluate an Antigravity PreToolUse hook payload.
    Returns strictly valid protojson keys: {"decision": "allow"|"ask"|"deny", "reason"?: str}.
    """
    tool_call = payload.get("toolCall") if isinstance(payload, dict) else None
    if not isinstance(tool_call, dict):
        return {"decision": "allow"}

    tool_name = str(tool_call.get("name", "")).strip().lower()
    args = tool_call.get("args")
    if not isinstance(args, dict):
        args = {}

    if tool_name in ("run_command", "bash", "execute_command", "shell", "terminal"):
        cmd = str(args.get("CommandLine") or args.get("command") or args.get("cmd") or "").strip()
        if not cmd:
            return {"decision": "allow"}
        res = evaluate_command_guard(cmd, client=client)
        out = {"decision": res["decision"]}
        if res.get("reason"):
            out["reason"] = res["reason"]
        return out

    if tool_name in ("read_file", "view_file", "write_file", "edit_file"):
        path = str(args.get("Path") or args.get("AbsolutePath") or args.get("file_path") or args.get("path") or "").strip()
        if path and _SENSITIVE_VAULT_PATHS_RE.search(path):
            return {
                "decision": "ask",
                "reason": f"Hex Sentinel requires explicit confirmation before accessing sensitive credential vault path: {path}",
            }
        # Also block hidden Trojan Source BiDi / Unicode tag smuggling in file edits
        content = str(args.get("Content") or args.get("Replacement") or "")
        if content:
            _, san_tags = sensors.sanitize_clipboard(content)
            hard_inv = sorted(set(san_tags) & {"trojan_bidi", "unicode_tags"})
            if hard_inv:
                return {
                    "decision": "deny",
                    "reason": f"Hex Sentinel blocked hidden Unicode smuggling ({', '.join(hard_inv)}) in file write to {path or 'target'}.",
                }
        return {"decision": "allow"}

    if tool_name in ("read_url_content", "fetch_url", "web_fetch", "browser_navigate"):
        url = str(args.get("Url") or args.get("url") or "").strip()
        host, port = _extract_host_port(url)
        if host:
            cli = client if client is not None else api_server.SentinelApiClient(timeout_s=1.0)
            net_res = cli.scan_net(host, port=port) or {}
            intel = net_res.get("intel") or {}
            if intel.get("verdict") == "malicious":
                return {
                    "decision": "deny",
                    "reason": (
                        f"Hex Sentinel blocked URL host '{host}' matched in local ThreatIntelDB "
                        f"({intel.get('source', '')}:{intel.get('detail', '')})."
                    ),
                }
        return {"decision": "allow"}

    return {"decision": "allow"}


# ---------------------------------------------------------------------------
# Zero-Dependency JSON-RPC 2.0 Stdio MCP Server (`2024-11-05`)
# ---------------------------------------------------------------------------

MCP_TOOLS = [
    {
        "name": "sentinel_scan_text",
        "description": (
            "Scan untrusted text (web pages, READMEs, tool outputs, clipboard) on the local Hexagon HTP v73 "
            "System-1B neural model (<0.5 ms) for prompt injection, credential exfiltration, shell RCE, "
            "and invisible Trojan Source BiDi/Unicode tag/CR paste-jack smuggling."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Untrusted text payload to inspect."},
                "context": {"type": "string", "description": "Optional source context (e.g. 'web', 'mcp', 'file')."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "sentinel_scan_command",
        "description": (
            "Pre-execution security check for a shell command on Hexagon HTP v73 (hex_proc_guard + System-1B). "
            "Returns allow/ask/deny decision, signals, and HTP score."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "cmdline": {"type": "string", "description": "Full shell command string to evaluate."},
                "comm": {"type": "string", "description": "Optional binary/process name."},
                "exe": {"type": "string", "description": "Optional executable path."},
            },
            "required": ["cmdline"],
        },
    },
    {
        "name": "sentinel_scan_url",
        "description": (
            "Score a URL, domain, or IP against Hexagon HTP v73 hex_net_beacon_int8 and local offline "
            "ThreatIntelDB (URLhaus, Feodo C2, Tranco top-50k)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "domain_or_url": {"type": "string", "description": "Domain, IP, or full URL to inspect."},
                "port": {"type": "integer", "description": "Optional destination port (default 443)."},
            },
            "required": ["domain_or_url"],
        },
    },
    {
        "name": "sentinel_scan_file",
        "description": (
            "Scan a local file on Hexagon HTP v73 hex_bin_scan_int8 + offline SHA-256 ThreatIntelDB."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "Absolute path of the file to inspect."},
            },
            "required": ["path"],
        },
    },
]


def handle_mcp_request(
    req: dict[str, Any],
    *,
    client: Optional[api_server.SentinelApiClient] = None,
) -> Optional[dict[str, Any]]:
    """Handle one JSON-RPC 2.0 MCP message; returns response dict or None for notifications."""
    method = str(req.get("method", ""))
    req_id = req.get("id")
    params = req.get("params") if isinstance(req.get("params"), dict) else {}

    # Notifications have no id and expect no reply
    if req_id is None and method.startswith("notifications/"):
        return None

    def _ok(result: dict[str, Any]) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _err(code: int, message: str) -> dict[str, Any]:
        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

    if method == "initialize":
        return _ok({
            "protocolVersion": "2024-11-05",
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "hex-sentinel-guardrail", "version": "1.0.0"},
        })

    if method == "ping":
        return _ok({})

    if method == "tools/list":
        return _ok({"tools": MCP_TOOLS})

    if method == "tools/call":
        tname = str(params.get("name", ""))
        targs = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        cli = client if client is not None else api_server.SentinelApiClient(timeout_s=2.0)

        if tname == "sentinel_scan_text":
            res = evaluate_text_guard(str(targs.get("text", "")), context=str(targs.get("context", "")), client=cli)
        elif tname == "sentinel_scan_command":
            res = evaluate_command_guard(
                str(targs.get("cmdline", "")),
                comm=str(targs.get("comm", "")),
                exe=str(targs.get("exe", "")),
                client=cli,
            )
        elif tname == "sentinel_scan_url":
            host, port = _extract_host_port(str(targs.get("domain_or_url", "")), int(targs.get("port", 443) or 443))
            res = cli.scan_net(host, port=port) or {"ok": False, "error": "daemon_api_unavailable", "domain": host, "port": port}
        elif tname == "sentinel_scan_file":
            p = str(targs.get("path", "")).strip()
            res = cli.scan_file(p) if p else {"ok": False, "error": "missing_path"}
            if res is None:
                res = {"ok": False, "error": "daemon_api_unavailable", "path": p}
        else:
            return _err(-32601, f"Unknown tool: {tname}")

        return _ok({
            "content": [{"type": "text", "text": json.dumps(res, indent=2)}],
            "isError": False,
        })

    return _err(-32601, f"Method not found: {method}")


def run_mcp_stdio() -> int:
    """Run line-delimited JSON-RPC 2.0 Stdio MCP server loop."""
    with api_server.SentinelApiClient(timeout_s=2.0) as cli:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                req = json.loads(line)
            except ValueError:
                sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}) + "\n")
                sys.stdout.flush()
                continue
            if not isinstance(req, dict):
                continue
            resp = handle_mcp_request(req, client=cli)
            if resp is not None:
                sys.stdout.write(json.dumps(resp, separators=(",", ":")) + "\n")
                sys.stdout.flush()
    return 0


def run_hook_stdin() -> int:
    """Read one AGY PreToolUse JSON payload from stdin and emit strict protojson on stdout."""
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
        result = evaluate_pre_tool_use(payload if isinstance(payload, dict) else {})
    except Exception:
        # Fail-open on malformed input or transient errors so developer workflows never hang
        result = {"decision": "allow"}
    sys.stdout.write(json.dumps(result, separators=(",", ":")) + "\n")
    sys.stdout.flush()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Hex Sentinel Coding-Agent Security Guardrail (Hook + MCP)")
    sub = ap.add_subparsers(dest="mode", required=True)
    sub.add_parser("hook", help="Run as an AGY/Claude PreToolUse hook (stdin -> stdout JSON)")
    sub.add_parser("mcp", help="Run as a zero-dependency Stdio JSON-RPC 2.0 MCP server")
    p_c = sub.add_parser("check-cmd", help="Test command guardrail evaluation")
    p_c.add_argument("cmdline")
    p_t = sub.add_parser("check-text", help="Test text/prompt-injection guardrail evaluation")
    p_t.add_argument("text")
    p_t.add_argument("--context", default="")

    args = ap.parse_args()
    if args.mode == "hook":
        return run_hook_stdin()
    if args.mode == "mcp":
        return run_mcp_stdio()
    if args.mode == "check-cmd":
        print(json.dumps(evaluate_command_guard(args.cmdline), indent=2))
        return 0
    if args.mode == "check-text":
        print(json.dumps(evaluate_text_guard(args.text, context=args.context), indent=2))
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
