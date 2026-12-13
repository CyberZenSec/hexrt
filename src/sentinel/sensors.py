#!/usr/bin/env python3
"""
sensors.py — Zero-Root Linux Telemetry & Feature Extractor for hex-sentinel

Collects real-time process lineage, fileless/memfd indicators, credential-vault fd accesses,
outbound sockets, static ELF/script attributes, DNS/network flow stats, and clipboard text
directly from /proc, ss, filesystem watchers, and Wayland wl-paste — producing compact
deterministic feature grids (with W=4 >= 4 for Qualcomm QAIRT 2.52 HTP v73 compatibility).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import hashlib
import ipaddress
import json
import math
import os
import re
import socket
import subprocess
import time
from pathlib import Path

import numpy as np

UNIVERSAL_SECRET_PATTERNS = (
    "/.ssh/", "/.gnupg/", "/.aws/", "/.kube/", "/.npmrc", "/.netrc",
    "/keyrings/", "/etc/shadow", "/.bash_history", "/.zsh_history",
)

BROWSER_PROFILE_PATTERNS = (
    "/Login Data", "/Cookies", "/.mozilla/", "/.config/chromium/Default/",
    "/.config/google-chrome/",
)

BROWSER_EXES = {"chrome", "chromium", "google-chrome", "firefox", "brave", "vivaldi-bin", "zen-bin"}

ELECTRON_APP_EXES = {
    "t3code", "electron", "code", "obsidian", "discord", "slack", "vesktop", "antigravity",
}

_PRIVATE_OR_TAILSCALE_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),  # Tailscale / RFC 6598 CGNAT
    ipaddress.ip_network("fc00::/7"),       # IPv6 ULA (incl. Tailscale IPv6)
)

TRUSTED_TLDS = {
    "com", "org", "net", "io", "dev", "edu", "gov", "archlinux", "local", "arpa",
    "lan", "internal", "co", "ai", "app", "cloud",
    "in", "tv", "kr", "uk", "de", "fr", "jp", "ca", "au", "eu", "me", "gg", "sh",
    "so", "to", "codes", "services", "network", "google", "page", "tech", "systems", "software",
}

TRUSTED_DOMAIN_SUFFIXES = (
    "github.com", "githubusercontent.com", "archlinux.org", "huggingface.co",
    "google.com", "googleapis.com", "googleusercontent.com", "gstatic.com",
    "cloudflare.com", "pypi.org", "npmjs.org", "mozilla.org", "kernel.org",
    "ts.net", "tailscale.com", "home.local", "home.arpa", "anthropic.com",
    "openai.com", "doubleclick.net", "apple.com",
    "fastly-edge.com", "fastly.net", "fastlylb.net", "cloudfront.net",
    "amazonaws.com", "akamaiedge.net", "akamai.net", "cloudflare-dns.com",
    "stripe.network", "stripe.com", "clerk.services", "adtrafficquality.google",
    "gvt1.com", "gvt2.com", "1e100.net", "wttr.in", "t3.codes", "pscp.tv",
    "storage.googleapis.com",
)

LOLBIN_PATTERNS = (
    "/dev/tcp/", "bash -i", "sh -i", "nc -e", "ncat -e", "mkfifo ",
    "base64 -d", "base64 --decode", "| sh", "| bash", "| zsh", "| python",
    "curl ", "wget ", "python -c", "python3 -c", "perl -e", "ruby -e",
    "chmod +x", "chmod 777", "nohup ", "setsid ", "ld_preload", "ptrace",
    "memfd", "exec(", "eval(", "__import__", "subprocess", "socket.connect",
    "urllib.request", "requests.post", "tar cz", "zip -r", "scp ", "rsync ",
)

BENIGN_DEV_EXES = {
    "gcc", "g++", "cc1", "cc1plus", "clang", "clang++", "ld", "lld", "cmake", "ninja", "make", "ctest",
    "git", "glab", "cargo", "rustc", "go", "node", "npm", "bun", "python", "python3", "pytest", "uv", "pip", "pip3",
    "chrome", "chromium", "firefox", "brave", "vivaldi-bin", "zen-bin",
    "electron", "code", "t3code", "obsidian", "discord", "slack", "vesktop", "antigravity", "agy", "opencode", "claude", "codex",
    "hyprland", "Hyprland", "quickshell", "waybar", "wl-paste", "xdg-desktop-portal",
    "pipewire", "wireplumber", "systemd", "dbus-daemon", "alacritty", "ghostty", "kitty", "foot",
    "nvim", "vim", "zsh", "bash", "btop", "btop-npu", "hexstat", "llama-server", "llama-cli", "whisper-cli",
    "ffmpeg", "mpv", "spotify", "superwhisper", "hex-asr-daemon", "omawrite",
    "podman", "netavark", "grep", "rg", "strings", "find", "awk", "sed", "head", "tail", "env", "chmod",
}

TOKEN_RE = re.compile(r"[a-zA-Z0-9_./:-]{2,}")

_INTERACTIVE_SH_RE = re.compile(r"\b(ba|da|z)?sh\s+-[a-bd-z]*i(?![a-z]*c)\b")
_INTERACTIVE_BASH_RE = re.compile(r"\bbash\s+-[a-bd-z]*i(?![a-z]*c)\b")
_SOCAT_EXEC_RE = re.compile(r"\b(?:exec:|system:|pty\b)")
_SOCAT_NET_PROTO_RE = re.compile(r"\b(?:tcp|tcp4|tcp6|openssl)(?:-connect)?:")
_SOCAT_NET_ADDR_RE = re.compile(r"\b(?:tcp|tcp4|tcp6|openssl)(?:-connect)?:(\[[^\]]+\]|[^:,\s]+):(\d+)\b")
_DEV_TCP_ADDR_RE = re.compile(r"/dev/tcp/([^/\s'\"`]+)/(\d+)")
_PIPE_SHELL_RE = re.compile(r"\|\s*(?:sudo\s+)?(?:\S*/)?(?:ba|da|z)?sh\b")
_PIPE_SH_RE = re.compile(r"\|\s*(?:sudo\s+)?(?:\S*/)?sh\b")
_PIPE_BASH_RE = re.compile(r"\|\s*(?:sudo\s+)?(?:\S*/)?bash\b")
_PIPE_ZSH_RE = re.compile(r"\|\s*(?:sudo\s+)?(?:\S*/)?zsh\b")
_PIPE_PYTHON_RE = re.compile(r"\|\s*(?:\S*/)?python3?(?:\.\d+)?\b")
_PY_C_FLAG_RE = re.compile(r"^\s+(?:-[a-z]+\s+)*-[a-z]*c\b")
_PY_DANGEROUS_CODE = ("exec(", "eval(", "compile(", "b64decode", "__import__")
_IP_PORT_RE = re.compile(r"\b(\d{1,3}(?:\.\d{1,3}){3}):(\d{2,5})\b")
_RC_FILE_RE = re.compile(r"(?:^|[/\s'\"~])(?:\.bashrc|\.zshrc|\.bash_profile|\.profile)\b")
_NULL_REDIR_RE = re.compile(r"(?:[012&]?>+\s*/dev/null|[012]>&[012])")
_RC_WRITE_MARKERS = (">>", ">", "tee ", "sed -i", "echo ", "cat <<", "cp ", "mv ")
_GTFOBINS_SHELL_RE = re.compile(
    r"\b(?:awk|gawk|mawk)\b.*system\s*\(\s*['\"]?(?:/usr)?(?:/bin/)?(?:ba|da|z)?sh\b"
    r"|\bfind\b.*-exec\s+(?:/usr)?(?:/bin/)?(?:ba|da|z)?sh\b"
)
_SSH_REV_TUNNEL_RE = re.compile(r"\bssh\b.*\s-[A-Za-z]*R\s+(?:[^\s:]+:)?\d+:")
_LOCAL_WORK_CTYPES_RE = re.compile(
    r"ctypes\.cdll(?:\.loadlibrary)?\s*\(\s*r?['\"](?:/home/user/work/|~/work/)[^'\"\s{}$]+?\.so(?:\.\d+)*['\"]"
)
_UV_FSDECODE_IMPORT_RE = re.compile(
    r"__import__\s*\(\s*['\"]os['\"]\s*\)\.fsdecode\s*\(\s*b['\"][^'\"]*?/\.cache/uv/[^'\"]*?['\"]\s*\)"
)
_URL_HOST_RE = re.compile(r"https?://(\[[^\]]+\]|[^/\s:'\"`;&|]+)")
_TMP_DROP_PATH_RE = re.compile(r"(?:-o|-O|>)\s*['\"]?(/(?:tmp|dev/shm)/[^\s'\"`;&|]+)")
_BENIGN_TMP_DATA_EXTS = (
    ".json", ".txt", ".log", ".csv", ".xml", ".yaml", ".yml",
    ".md", ".toml", ".html", ".svg", ".png", ".jpg", ".jpeg", ".pdf", ".out",
)
_PRIVATE_HOST_SUFFIXES = (".ts.net", ".local", ".lan", ".home.arpa", ".internal")


def is_private_or_tailscale_ip(host: str) -> bool:
    """Return True for RFC1918, Tailscale CGNAT (100.64/10), IPv6 ULA (fc00::/7), link-local, or loopback."""
    h = host.strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if "%" in h:
        h = h.split("%", 1)[0]
    if not h:
        return False
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_link_local:
        return True
    return any(ip in net for net in _PRIVATE_OR_TAILSCALE_NETS)


def is_electron_or_browser_app(comm: str, exe: str, cmdline: str = "") -> bool:
    """Return True for installed browsers and Chromium/Electron apps under system/opt/Playwright paths."""
    if (
        not exe
        or "memfd:" in exe
        or "(deleted)" in exe.lower()
        or exe.startswith(("/tmp/", "/dev/shm/", "/var/tmp/"))
        or "/downloads/" in exe.lower()
    ):
        return False
    comm_l = comm.lower()
    exe_base = os.path.basename(exe).lower()
    in_sys_bin = exe.startswith(("/usr/bin/", "/usr/lib/", "/usr/lib64/", "/opt/"))
    in_lib_opt = exe.startswith(("/usr/lib/", "/usr/lib64/", "/opt/"))
    in_playwright = "/.cache/ms-playwright/" in exe
    if (in_sys_bin or in_playwright) and (comm_l in BROWSER_EXES or exe_base in BROWSER_EXES):
        return True
    if in_lib_opt:
        if (
            comm_l in ELECTRON_APP_EXES
            or exe_base in ELECTRON_APP_EXES
            or comm_l.startswith("electron")
            or exe_base.startswith("electron")
        ):
            return True
        if any(
            flag in cmdline
            for flag in (
                "--utility-sub-type=network.mojom.NetworkService",
                "--type=utility",
                "--type=renderer",
            )
        ):
            return True
    elif in_sys_bin and (comm_l in ELECTRON_APP_EXES or exe_base in ELECTRON_APP_EXES):
        return True
    return False


def _is_private_or_tailscale_host(host: str) -> bool:
    h = host.strip().lower().rstrip(".")
    if "@" in h:
        h = h.rsplit("@", 1)[-1]
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if not h:
        return False
    if h == "localhost" or any(h.endswith(sfx) for sfx in _PRIVATE_HOST_SUFFIXES):
        return True
    return is_private_or_tailscale_ip(h)


def _is_benign_private_tmp_data_fetch(cmd_l: str) -> bool:
    """Return True when curl/wget downloads strictly non-executable data files to /tmp from private/Tailscale hosts."""
    urls = _URL_HOST_RE.findall(cmd_l)
    if not urls or not all(_is_private_or_tailscale_host(u) for u in urls):
        return False
    drops = _TMP_DROP_PATH_RE.findall(cmd_l)
    if not drops:
        return False
    for path in drops:
        clean_p = path.strip("'\"`).,;:")
        if not clean_p.endswith(_BENIGN_TMP_DATA_EXTS):
            return False
    return True


def _all_ips_private_in_cmd(cmd_l: str) -> bool:
    ips = re.findall(r"\b(\d{1,3}(?:\.\d{1,3}){3})\b", cmd_l)
    if not ips:
        return False
    valid = 0
    for ip_s in ips:
        try:
            ipaddress.ip_address(ip_s)
        except ValueError:
            continue
        valid += 1
        if not is_private_or_tailscale_ip(ip_s):
            return False
    return valid > 0


def _is_suspicious_socat(cmd_l: str) -> bool:
    if "socat " not in cmd_l:
        return False
    if _SOCAT_EXEC_RE.search(cmd_l):
        return True
    if not _SOCAT_NET_PROTO_RE.search(cmd_l):
        return False
    matches = list(_SOCAT_NET_ADDR_RE.finditer(cmd_l))
    if not matches:
        if re.search(r"tcp[46]?:\$\{?[a-z_][a-z0-9_]*\}?:22\b", cmd_l) and _all_ips_private_in_cmd(cmd_l):
            return False
        return True
    for m in matches:
        host, port = m.group(1), int(m.group(2))
        if not (is_private_or_tailscale_ip(host) and port == 22):
            return True
    return False


def _is_suspicious_dev_tcp(cmd_l: str) -> bool:
    if "/dev/tcp/" not in cmd_l:
        return False
    if any(k in cmd_l for k in ("0>&", ">&", "0<&", "exec 0<", "bash -i ", "sh -i ")) or _INTERACTIVE_SH_RE.search(cmd_l):
        return True
    matches = list(_DEV_TCP_ADDR_RE.finditer(cmd_l))
    if not matches:
        if re.search(r"exec\s+[3-9]<>/dev/tcp/\$\{?[a-z_][a-z0-9_]*\}?/\d+\b", cmd_l) and _all_ips_private_in_cmd(cmd_l):
            return False
        return True
    is_fd_probe = bool(re.search(r"exec\s+[3-9]<>/dev/tcp/", cmd_l))
    for m in matches:
        host, port = m.group(1), int(m.group(2))
        if is_private_or_tailscale_ip(host) and (port == 22 or is_fd_probe):
            continue
        return True
    return False


def _is_suspicious_pipe_python(cmd_l: str) -> bool:
    for m in _PIPE_PYTHON_RE.finditer(cmd_l):
        tail = cmd_l[m.end():]
        if re.match(r"\s+(?:-[a-z]+\s+)*-m\s+[a-z0-9_.]+\b", tail):
            if any(k in tail for k in _PY_DANGEROUS_CODE):
                return True
            continue
        if not _PY_C_FLAG_RE.match(tail):
            return True
        if any(k in tail for k in _PY_DANGEROUS_CODE):
            return True
    return False


def _matches_domain_suffix(dom: str, suffixes: tuple[str, ...]) -> bool:
    return any(dom == s or dom.endswith("." + s) for s in suffixes)


def shannon_entropy(data: bytes) -> float:
    if not data:
        return 0.0
    counts = np.bincount(np.frombuffer(data, dtype=np.uint8), minlength=256)
    probs = counts[counts > 0] / float(len(data))
    return float(-np.sum(probs * np.log2(probs)))


@dataclass
class ProcEvent:
    pid: int
    ppid: int
    uid: int
    comm: str
    parent_comm: str
    exe: str
    cmdline: str
    is_memfd: bool = False
    is_deleted: bool = False
    is_tmp_exec: bool = False
    cred_access_count: int = 0
    cred_paths: list[str] = field(default_factory=list)
    outbound_conns: int = 0


def scan_live_processes(include_ss: bool = True) -> list[ProcEvent]:
    """Snapshot all accessible processes from /proc without requiring root."""
    comm_by_pid: dict[int, str] = {}
    ppid_by_pid: dict[int, int] = {}
    uid_by_pid: dict[int, int] = {}

    proc_root = Path("/proc")
    pids = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        try:
            st = (entry / "status").read_text(errors="ignore")
            comm = ""
            ppid = 0
            uid = -1
            for line in st.splitlines():
                if line.startswith("Name:"):
                    comm = line.split(":", 1)[1].strip()
                elif line.startswith("PPid:"):
                    ppid = int(line.split(":", 1)[1].strip())
                elif line.startswith("Uid:"):
                    uid = int(line.split(":", 1)[1].strip().split()[0])
            comm_by_pid[pid] = comm
            ppid_by_pid[pid] = ppid
            uid_by_pid[pid] = uid
            pids.append(pid)
        except OSError:
            continue

    # Quick socket count per PID via ss (best effort, zero root)
    conn_counts: dict[int, int] = {}
    if include_ss:
        try:
            out = subprocess.check_output(["ss", "-tunpH"], text=True, stderr=subprocess.DEVNULL, timeout=3)
            for line in out.splitlines():
                if "ESTAB" not in line and "SYN-SENT" not in line:
                    continue
                if "127.0.0.1:" in line or "[::1]:" in line:
                    continue
                for m in re.finditer(r"pid=(\d+)", line):
                    p = int(m.group(1))
                    conn_counts[p] = conn_counts.get(p, 0) + 1
        except Exception:
            pass

    events: list[ProcEvent] = []
    for pid in pids:
        pdir = proc_root / str(pid)
        try:
            raw_cmd = (pdir / "cmdline").read_bytes()
            cmdline = raw_cmd.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
        except OSError:
            cmdline = ""
        try:
            exe = os.readlink(pdir / "exe")
        except OSError:
            exe = ""

        if not cmdline and not exe:
            continue  # kernel thread

        is_memfd = "memfd:" in exe
        is_deleted = exe.endswith(" (deleted)")
        is_tmp = exe.startswith(("/tmp/", "/dev/shm/", "/var/tmp/")) or "/Downloads/" in exe

        comm = comm_by_pid.get(pid, "")
        is_legit_browser = is_electron_or_browser_app(comm, exe, cmdline)

        cred_paths: list[str] = []
        try:
            for fde in (pdir / "fd").iterdir():
                try:
                    target = os.readlink(fde)
                    if any(pat in target for pat in UNIVERSAL_SECRET_PATTERNS):
                        cred_paths.append(target)
                    elif not is_legit_browser and any(pat in target for pat in BROWSER_PROFILE_PATTERNS):
                        cred_paths.append(target)
                except OSError:
                    continue
        except OSError:
            pass

        ppid = ppid_by_pid.get(pid, 0)
        events.append(ProcEvent(
            pid=pid,
            ppid=ppid,
            uid=uid_by_pid.get(pid, -1),
            comm=comm_by_pid.get(pid, ""),
            parent_comm=comm_by_pid.get(ppid, ""),
            exe=exe,
            cmdline=cmdline,
            is_memfd=is_memfd,
            is_deleted=is_deleted,
            is_tmp_exec=is_tmp,
            cred_access_count=len(cred_paths),
            cred_paths=cred_paths[:4],
            outbound_conns=conn_counts.get(pid, 0),
        ))
    return events


def featurize_proc(ev: ProcEvent) -> np.ndarray:
    """Convert ProcEvent into a [1, 128, 4, 4] uint8 tensor for Hexagon HTP v73 hex_proc_guard."""
    vec = np.zeros(128, dtype=np.float32)
    raw_cmd = ev.cmdline or ""
    exe_l = (ev.exe or "").lower()
    # Strip LLM CLI prompt text (-p / --prompt) so local inference never triggers shell RCE features on prompt strings
    if ev.comm in ("llama-cli", "llama-server", "llama-completion", "whisper-cli") and not ev.is_memfd and not ev.is_tmp_exec:
        raw_cmd = re.sub(r"\s+(?:-p|--prompt)\s+.*$", "", raw_cmd, flags=re.S)
    cmd_l = raw_cmd.lower()

    is_clean_test_runner = (
        ev.parent_comm in ("ctest", "pytest", "ninja", "make", "cargo", "go")
        and not ev.is_memfd
        and not ev.is_deleted
        and ev.outbound_conns == 0
        and ev.cred_access_count == 0
    )
    is_tmp_venv = (
        (
            bool(re.match(r"^/tmp/[^/]+/bin/(?:python3?(?:\.\d+)?|pip3?|pytest)$", exe_l))
            or bool(re.match(r"^/home/[^/]+/\.cache/uv/builds-v\d+/[^/]+/bin/(?:python3?(?:\.\d+)?|pip3?)$", exe_l))
        )
        and not ev.is_memfd
        and not ev.is_deleted
        and ev.cred_access_count == 0
    )
    is_readonly_search = bool(re.match(r"^(?:\S*/)?(?:grep|egrep|fgrep|rg|ag|ack|strings|diff)\b", cmd_l.strip()))

    is_socat_shell = _is_suspicious_socat(cmd_l)
    is_dev_tcp = _is_suspicious_dev_tcp(cmd_l)
    is_interactive_sh = bool(_INTERACTIVE_SH_RE.search(cmd_l))
    is_interactive_bash = bool(_INTERACTIVE_BASH_RE.search(cmd_l))
    is_mkfifo_nc = ("mkfifo " in cmd_l) and bool(re.search(r"\bnc(?:at)?\b", cmd_l))
    is_pipe_shell = bool(_PIPE_SHELL_RE.search(cmd_l))
    is_pipe_python = _is_suspicious_pipe_python(cmd_l)
    is_real_ld_preload = (
        bool(re.search(r"(?:^|[\s;|&(])(?:env\s+|export\s+)?ld_preload\s*=\s*[^\s]", cmd_l))
        and not is_readonly_search
    )

    cmd_no_null_redir = _NULL_REDIR_RE.sub("", cmd_l)
    is_rc_write = bool(_RC_FILE_RE.search(cmd_l)) and any(w in cmd_no_null_redir for w in _RC_WRITE_MARKERS)

    # 0..15: high-signal behavioral / lineage flags
    vec[0] = 1.0 if ev.is_memfd else 0.0
    vec[1] = 1.0 if ev.is_deleted else 0.0
    vec[2] = 1.0 if (ev.is_tmp_exec and not is_clean_test_runner and not is_tmp_venv) else 0.0
    vec[3] = min(ev.cred_access_count / 2.0, 1.0)
    vec[4] = min(ev.outbound_conns / 4.0, 1.0)
    vec[5] = 1.0 if (ev.cred_access_count > 0 and ev.outbound_conns > 0) else 0.0
    vec[6] = 1.0 if (
        not is_readonly_search
        and any(s in cmd_l for s in ("/.ssh", "/.gnupg", "/.aws", "id_rsa", "id_ed25519", "/cookies", "cookies.sqlite", "login data", ".config/chromium", ".config/google-chrome", ".mozilla/", "/etc/shadow"))
    ) else 0.0
    vec[7] = 1.0 if (
        is_socat_shell
        or is_dev_tcp
        or is_interactive_sh
        or is_mkfifo_nc
        or bool(_SSH_REV_TUNNEL_RE.search(raw_cmd))
        or any(s in cmd_l for s in ("nc -e", "ncat -e", "pty.spawn"))
    ) else 0.0
    vec[8] = 1.0 if any(s in cmd_l for s in ("base64 -d", "base64 --decode", "b64decode", "frombase64", "xxd -r")) else 0.0
    vec[9] = 1.0 if (is_pipe_shell or is_pipe_python) else 0.0
    vec[10] = 1.0 if any(s in cmd_l for s in ("curl ", "wget ", "urllib", "requests.post", "http://", "https://")) else 0.0
    vec[11] = 1.0 if (vec[10] > 0 and (vec[9] > 0 or vec[8] > 0 or vec[6] > 0)) else 0.0
    _ctypes_hits = len(re.findall(r"ctypes\.cdll", cmd_l))
    _work_ctypes_matches = list(_LOCAL_WORK_CTYPES_RE.finditer(cmd_l))
    is_local_work_ctypes = (
        _ctypes_hits > 0
        and len(_work_ctypes_matches) == _ctypes_hits
        and all(".." not in m.group(0) for m in _work_ctypes_matches)
        and not ev.is_memfd
        and not ev.is_deleted
        and vec[2] == 0.0
        and ev.cred_access_count == 0
        and ev.outbound_conns == 0
        and vec[6] == 0.0
        and vec[7] == 0.0
        and vec[8] == 0.0
        and vec[9] == 0.0
        and vec[10] == 0.0
        and not any(s in cmd_l for s in (
            "eval(", "exec(", "__import__", "os.system(", "subprocess.popen",
            "socket.", "connect(", "base64", "nc ", "ncat ", "socat ",
        ))
        and not bool(_GTFOBINS_SHELL_RE.search(cmd_l))
    )
    _import_hits = len(re.findall(r"__import__", cmd_l))
    _uv_fsdecode_matches = list(_UV_FSDECODE_IMPORT_RE.finditer(cmd_l))
    is_uv_fsdecode_import = (
        _import_hits > 0
        and len(_uv_fsdecode_matches) == _import_hits
        and all(".." not in m.group(0) for m in _uv_fsdecode_matches)
        and not ev.is_memfd
        and not ev.is_deleted
        and vec[2] == 0.0
        and ev.cred_access_count == 0
        and ev.outbound_conns == 0
        and vec[6] == 0.0
        and vec[7] == 0.0
        and vec[8] == 0.0
        and vec[9] == 0.0
        and vec[10] == 0.0
        and not any(s in cmd_l for s in (
            "eval(", "exec(", "os.system(", "subprocess.popen",
            "socket.", "connect(", "base64", "nc ", "ncat ", "socat ",
        ))
        and not bool(_GTFOBINS_SHELL_RE.search(cmd_l))
    )
    vec[12] = 1.0 if (
        any(s in cmd_l for s in ("eval(", "exec(", "os.system(", "subprocess.popen"))
        or ("__import__" in cmd_l and not is_uv_fsdecode_import)
        or ("ctypes.cdll" in cmd_l and not is_local_work_ctypes)
        or bool(_GTFOBINS_SHELL_RE.search(cmd_l))
    ) else 0.0
    has_tmp_chmod_drop = ("chmod +x /tmp" in cmd_l) and (vec[10] > 0 or vec[7] > 0 or vec[8] > 0 or vec[9] > 0)
    vec[13] = 1.0 if (
        is_real_ld_preload
        or has_tmp_chmod_drop
        or any(s in cmd_l for s in ("chmod 777", "chmod u+s", "chmod +s", "chmod 4755", "chmod 4777", "crontab", "/etc/systemd"))
        or is_rc_write
    ) else 0.0
    vec[14] = min(shannon_entropy(raw_cmd.encode("utf-8", errors="ignore")) / 6.0, 1.0) if len(raw_cmd) > 40 else 0.0
    vec[15] = min(len(raw_cmd) / 400.0, 1.0)

    # 16..23: parent-child anomaly & benign dev context
    shell_set = {"sh", "bash", "zsh", "dash", "fish"}
    interp_set = {"python", "python3", "node", "perl", "ruby", "php"}
    pkg_parent = {"npm", "pip", "pip3", "uv", "cargo", "yarn", "pnpm"}
    vec[16] = 1.0 if (ev.parent_comm in pkg_parent and (ev.comm in shell_set or ev.comm in interp_set) and (vec[10] > 0 or vec[6] > 0 or vec[8] > 0)) else 0.0
    vec[17] = 1.0 if (ev.parent_comm in ("chromium", "firefox", "electron", "code", "t3code", "antigravity") and ev.comm in shell_set and (vec[7] > 0 or vec[8] > 0 or vec[9] > 0)) else 0.0
    vec[18] = 1.0 if (
        ev.comm in BENIGN_DEV_EXES
        and vec[0] == 0 and vec[1] == 0 and vec[2] == 0 and vec[3] == 0
        and vec[6] == 0 and vec[7] == 0 and vec[8] == 0 and vec[9] == 0
        and vec[12] == 0 and vec[13] == 0
    ) else 0.0
    vec[19] = 1.0 if exe_l.startswith(("/usr/bin/", "/usr/lib/", "/bin/", "/opt/")) else 0.0
    vec[20] = 1.0 if ("postinstall" in cmd_l or "setup.py" in cmd_l) and (vec[10] > 0 or vec[8] > 0) else 0.0

    has_public_ip_port = False
    for m in _IP_PORT_RE.finditer(ev.cmdline):
        ip_str = m.group(1)
        try:
            ipaddress.ip_address(ip_str)
        except ValueError:
            continue
        if not is_private_or_tailscale_ip(ip_str):
            has_public_ip_port = True
            break
    vec[21] = 1.0 if has_public_ip_port else 0.0
    is_tmp_drop = bool(re.search(r"(?:-o|-O|>)\s*/(?:tmp|dev/shm)/", cmd_l))
    if (
        is_tmp_drop
        and vec[6] == 0.0
        and vec[7] == 0.0
        and vec[8] == 0.0
        and vec[9] == 0.0
        and vec[12] == 0.0
        and vec[13] == 0.0
        and vec[21] == 0.0
        and _is_benign_private_tmp_data_fetch(cmd_l)
    ):
        is_tmp_drop = False
    vec[22] = 1.0 if ("/tmp/" in cmd_l or "/dev/shm/" in cmd_l) and (is_tmp_drop or vec[13] > 0 or vec[7] > 0 or vec[8] > 0 or vec[9] > 0) else 0.0
    vec[23] = 1.0 if (vec[6] > 0 and vec[10] > 0) else 0.0  # classic credential exfil combo!

    has_any_core_threat = any(
        vec[i] > 0.0 for i in (0, 1, 3, 6, 7, 8, 9, 11, 12, 13, 21)
    )
    # 24..127: hashed LOLBin & cmdline n-gram buckets
    gated_lolbins = {
        "/dev/tcp/": is_dev_tcp,
        "bash -i": is_interactive_bash,
        "sh -i": is_interactive_sh,
        "| sh": bool(_PIPE_SH_RE.search(cmd_l)),
        "| bash": bool(_PIPE_BASH_RE.search(cmd_l)),
        "| zsh": bool(_PIPE_ZSH_RE.search(cmd_l)),
        "| python": is_pipe_python,
        "ld_preload": is_real_ld_preload,
        "python -c": ("python -c" in cmd_l) and has_any_core_threat,
        "python3 -c": ("python3 -c" in cmd_l) and has_any_core_threat,
        "subprocess": ("subprocess" in cmd_l) and has_any_core_threat,
        "chmod +x": ("chmod +x" in cmd_l) and (has_any_core_threat or vec[10] > 0.0),
        "__import__": ("__import__" in cmd_l) and not is_uv_fsdecode_import,
        "memfd": ev.is_memfd or ("memfd_create" in cmd_l),
    }
    for idx, pat in enumerate(LOLBIN_PATTERNS):
        if idx >= 32:
            break
        hit = gated_lolbins[pat] if pat in gated_lolbins else (pat in cmd_l)
        if hit:
            vec[24 + idx] = 1.0
    for tok in TOKEN_RE.findall(cmd_l)[:80]:
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=2).digest(), "little") % 72
        vec[56 + h] = min(vec[56 + h] + 0.35, 1.0)

    # Tile cleanly into [1, 128, 4, 4] (4x4 spatial grid so QAIRT 2.52 HTP v73 has H>=4 & W>=4!)
    u8 = np.clip(np.round(vec * 255.0), 0, 255).astype(np.uint8).reshape(1, 128, 1, 1)
    return np.broadcast_to(u8, (1, 128, 4, 4)).copy()


def featurize_net_flow(domain: str, dst_port: int = 443, beacon_cv: float = 1.0,
                       bytes_out: int = 1000, bytes_in: int = 5000, conn_rate: float = 0.1) -> np.ndarray:
    """Convert DNS domain + network flow statistics into [1, 128, 4, 4] uint8 tensor for hex_net_beacon."""
    vec = np.zeros(128, dtype=np.float32)
    dom = _strip_brackets(domain.lower().strip().rstrip("."))
    is_ipv4 = bool(re.fullmatch(r"\d{1,3}(?:\.\d{1,3}){3}", dom))
    is_ip = is_ipv4 or (":" in dom)
    is_priv_ip = is_ip and is_private_or_tailscale_ip(dom)
    is_ptr = (not is_ip) and dom.endswith((".in-addr.arpa", ".ip6.arpa"))
    labels = dom.split(".") if dom else [""]
    sld = labels[-2] if len(labels) >= 2 else labels[0]
    tld = labels[-1] if labels else ""
    sub = ".".join(labels[:-2]) if len(labels) > 2 else ""

    ratio = bytes_out / float(bytes_in + bytes_out + 1)

    if is_ptr:
        vec[10] = 1.0
        vec[23] = 1.0
    elif not is_ip:
        vowels = sum(ch in "aeiou" for ch in sld)
        digits = sum(ch.isdigit() for ch in dom)
        hyphens = dom.count("-")
        alphas = max(sum(ch.isalpha() for ch in sld), 1)
        max_cons = max((len(m.group(0)) for m in re.finditer(r"[bcdfghjklmnpqrstvwxyz]+", sld)), default=0)

        # Structural & DGA entropy features (only meaningful on domain names, not raw IPs or PTRs)
        vec[0] = min(len(dom) / 60.0, 1.0)
        vec[1] = min(len(sld) / 30.0, 1.0)
        vec[2] = min(len(sub) / 40.0, 1.0)
        vec[3] = min(shannon_entropy(sld.encode()) / 4.5, 1.0)
        vec[4] = min(shannon_entropy(dom.encode()) / 5.0, 1.0)
        if len(sld) >= 7:
            vec[5] = 1.0 - min(vowels / float(alphas), 1.0)  # high consonant ratio = DGA!
            vec[6] = min(max_cons / 8.0, 1.0)                # long consonant clusters = DGA!
        vec[7] = min(digits / max(len(dom), 1) * 3.0, 1.0)
        vec[8] = min(hyphens / 5.0, 1.0)
        vec[9] = 1.0 if tld in ("xyz", "top", "ru", "tk", "pw", "cc", "onion", "su", "gq", "ml", "cf", "click", "zip") else 0.0
        vec[10] = 1.0 if tld in TRUSTED_TLDS else 0.0
        vec[11] = 1.0 if ("xn--" in dom) else 0.0  # Punycode homograph phishing!
        vec[23] = 1.0 if _matches_domain_suffix(dom, TRUSTED_DOMAIN_SUFFIXES) else 0.0
        if vec[23] == 0.0:
            vec[12] = 1.0 if (
                (any(k in dom for k in ("login", "verify", "secure", "account", "signin", "wallet", "auth-", "update-", "support-")) and vec[10] == 0.0)
                or (hyphens >= 2 and any(k in dom for k in ("login", "verify", "paypal", "github", "google", "apple", "microsoft", "bank")))
            ) else 0.0
        vec[21] = 1.0 if (vec[3] > 0.72 and len(sld) >= 12 and vec[5] > 0.70) else 0.0  # DGA signature!
        if vec[23] == 0.0 and not dom.endswith(".arpa") and sub:
            sub_labels = sub.split(".")
            has_tunnel_label = any(
                len(lbl) >= 26
                and lbl.count("-") <= 1
                and shannon_entropy(lbl.encode()) > 3.6
                for lbl in sub_labels
            )
            vec[22] = 1.0 if (
                has_tunnel_label
                or (len(sub) > 36 and shannon_entropy(sub.encode()) > 4.0)
            ) else 0.0
    elif is_priv_ip:
        # Private LAN / Tailscale IP: benign by default across LAN service ports; flag only genuine C2 / massive exfil / backdoor ports
        vec[10] = 1.0
        vec[13] = 1.0 if (
            (beacon_cv < 0.15 and conn_rate >= 0.5)
            or (bytes_out > 2_000_000 and ratio > 0.90)
            or dst_port in (4444, 1337, 31337)
        ) else 0.0
    else:
        # Raw public IP flow: suspicious on non-standard port, periodic C2 beacon, or massive upload exfil
        vec[10] = 1.0 if dst_port in (80, 443, 53, 22, 123, 5228, 5222, 993, 587, 3478, 41641) else 0.0
        vec[13] = 1.0 if (
            dst_port not in (80, 443, 53, 22, 123, 5228, 5222, 993, 587, 3478, 41641)
            or beacon_cv < 0.15
            or (bytes_out > 200_000 and ratio > 0.85)
        ) else 0.0

    # C2 beaconing & exfil telemetry
    priv_backdoor = is_priv_ip and dst_port in (4444, 1337, 31337, 6667, 9001, 9050)
    if is_priv_ip:
        # On private LAN / Tailscale peers, slow periodic browser/app polling (rate < 0.25) is normal;
        # keep full beacon sensitivity on rapid C2 beacons (rate >= 0.25) or known backdoor ports!
        vec[14] = max(0.0, 1.0 - min(beacon_cv, 1.0)) if (conn_rate >= 0.25 or priv_backdoor) else 0.0
    else:
        vec[14] = max(0.0, 1.0 - min(beacon_cv, 1.0))  # low jitter CV (<0.12) = periodic C2 beacon!
    vec[15] = 1.0 if (beacon_cv < 0.15 and conn_rate >= 0.5) else 0.0
    vec[16] = ratio if (vec[23] == 0.0 and not is_priv_ip) else min(ratio, 0.5)
    if is_priv_ip:
        vec[17] = 1.0 if (bytes_out > 2_000_000 and ratio > 0.90) else 0.0
        vec[18] = 1.0 if priv_backdoor else 0.0
    else:
        vec[17] = 1.0 if (bytes_out > 200_000 and ratio > 0.85 and vec[23] == 0.0) else 0.0
        vec[18] = 1.0 if dst_port in (4444, 1337, 31337, 6667, 9001, 9050, 8443, 5555) else 0.0
    vec[19] = 1.0 if dst_port in (80, 443, 53, 22, 123, 5228, 5222, 993, 587, 3478, 41641) else 0.0
    vec[20] = min(conn_rate / 5.0, 1.0)

    # Character bigram hashes (24..127)
    if not is_ip and not is_ptr:
        for i in range(max(0, len(dom) - 1)):
            bg = dom[i : i + 2].encode()
            h = int.from_bytes(hashlib.blake2b(bg, digest_size=2).digest(), "little") % 104
            vec[24 + h] = min(vec[24 + h] + 0.3, 1.0)

    u8 = np.clip(np.round(vec * 255.0), 0, 255).astype(np.uint8).reshape(1, 128, 1, 1)
    return np.broadcast_to(u8, (1, 128, 4, 4)).copy()


def featurize_file_bytes(data: bytes, filename: str = "") -> np.ndarray:
    """Convert static ELF/script bytes into [1, 8, 16, 4] uint8 tensor for hex_bin_scan."""
    vec = np.zeros(128, dtype=np.float32)
    sample = data[:65536]
    ent = shannon_entropy(sample)
    is_elf = sample.startswith(b"\x7fELF")
    is_script = sample.startswith(b"#!") or filename.lower().endswith((".sh", ".py", ".js", ".ts", ".pl", ".rb", ".ps1"))
    text_l = sample.decode("utf-8", errors="ignore").lower()
    is_eicar = "eicar-standard-antivirus-test-file" in text_l
    is_data_blob = (
        not is_elf
        and not is_script
        and not is_eicar
        and filename.lower().endswith((
            ".json", ".log", ".txt", ".onnx", ".gguf", ".pt", ".pth", ".safetensors",
            ".npy", ".npz", ".png", ".jpg", ".jpeg", ".webp", ".svg",
            ".mp4", ".mkv", ".wav", ".mp3", ".pdf", ".csv", ".xml",
            ".yaml", ".yml", ".toml", ".lock", ".pid", ".sqlite", ".db",
            ".xlsx", ".docx", ".pptx", ".ods", ".odt", ".odp",
            ".zip", ".gz", ".bz2", ".xz", ".zst", ".7z", ".tar",
        ))
    )
    if is_data_blob:
        u8 = np.zeros((1, 128, 4, 4), dtype=np.uint8)
        return u8

    vec[0] = 1.0 if is_elf else 0.0
    vec[1] = 1.0 if is_script else 0.0
    vec[2] = min(ent / 8.0, 1.0) if (is_elf or is_script) else 0.0  # Only flag high entropy on executables/scripts, not PNG/MP4/ONNX data blobs!
    vec[3] = 1.0 if (is_elf and ent > 7.2) else 0.0  # UPX / encrypted packed ELF!
    vec[4] = 1.0 if (b"UPX!" in sample or b"UPX0" in sample) else 0.0
    vec[5] = 1.0 if ("/dev/tcp/" in text_l or "bash -i" in text_l or "nc -e" in text_l or "pty.spawn" in text_l) else 0.0
    vec[6] = 1.0 if ("base64" in text_l and ("exec(" in text_l or "eval(" in text_l or "| sh" in text_l or "| bash" in text_l or "decode" in text_l)) else 0.0
    vec[7] = 1.0 if ("memfd_create" in text_l or "fexecve" in text_l) else 0.0
    vec[8] = 1.0 if ("ptrace" in text_l and ("socket" in text_l or "connect" in text_l)) else 0.0
    vec[9] = 1.0 if any(s in text_l for s in ("/.ssh/id_", "/etc/shadow", "login data", "cookies.sqlite", "wallet.dat", "seed phrase", "mnemonic")) else 0.0
    vec[10] = 1.0 if any(s in text_l for s in ("curl ", "wget ", "urllib", "requests.post", "http.client", "socket.socket")) else 0.0
    vec[11] = 1.0 if (vec[9] > 0 and vec[10] > 0) else 0.0  # infostealer exfil combo!
    vec[12] = 1.0 if ("ld_preload" in text_l or "/etc/ld.so.preload" in text_l) else 0.0
    vec[13] = 1.0 if ("crontab" in text_l or ".config/autostart" in text_l or "systemctl enable" in text_l) and (vec[5] > 0 or vec[6] > 0 or vec[9] > 0) else 0.0
    # Long high-entropy base64/hex blob inside a script (classic obfuscated dropper!)
    b64_runs = re.findall(r"[A-Za-z0-9+/=]{60,}", sample.decode("latin1", errors="ignore"))
    hex_runs = re.findall(r"(?:\\x[0-9a-fA-F]{2}){16,}", text_l)
    vec[14] = 1.0 if (is_script and (len(b64_runs) > 0 or len(hex_runs) > 0)) else 0.0
    vec[15] = 1.0 if ("eicar-standard-antivirus-test-file" in text_l) else 0.0
    vec[16] = 1.0 if ("rm -rf /" in text_l or "dd if=/dev/zero of=/dev/" in text_l or "mkfs." in text_l) else 0.0
    vec[17] = 1.0 if ("xor" in text_l and "marshal.loads" in text_l) or ("zlib.decompress" in text_l and "exec(" in text_l) else 0.0
    vec[18] = 1.0 if ("stratum+tcp://" in text_l or "xmrig" in text_l or "monero" in text_l) else 0.0  # cryptominer!
    vec[19] = min(len(sample) / 65536.0, 1.0)

    # Byte-histogram coarse profile (20..51) + hashed suspicious strings (52..127)
    if len(sample) > 0:
        hist = np.bincount(np.frombuffer(sample, dtype=np.uint8) >> 3, minlength=32).astype(np.float32)
        hist /= max(float(hist.max()), 1.0)
        vec[20:52] = hist
    for tok in TOKEN_RE.findall(text_l)[:120]:
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=2).digest(), "little") % 76
        vec[52 + h] = min(vec[52 + h] + 0.3, 1.0)

    u8 = np.clip(np.round(vec * 255.0), 0, 255).astype(np.uint8).reshape(1, 128, 1, 1)
    return np.broadcast_to(u8, (1, 128, 4, 4)).copy()


BIDI_CHARS = set("\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069")
ZERO_WIDTH_CHARS = set("\u200b\u200c\u200d\u2060\ufeff")

_ANSI_CSI_RE = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
_ANSI_INJECTION_CSI_RE = re.compile(r"\x1b\[(?:\?2004[lh]|[0-2]?[KJ]|\d*[A-Hf]|(?:[0-9;]*;)?8m)")
_CR_PASTEJACK_RE = re.compile(r"\r(?!\n)")
_CLIP_DANGEROUS_CMD_MARKERS = (
    "curl ", "wget ", "sudo ", "rm ", "rm\t", "| sh", "| bash", "| zsh", "| python",
    "base64 -d", "base64 --decode", "/dev/tcp/", "nc -e", "ncat -e", "mkfifo ",
    "chmod ", "chown ", "eval ", "exec ", "sh -c", "bash -c", "python -c", "python3 -c",
    "~/.ssh", "/etc/shadow", "dd if=", "mkfs.",
)


def sanitize_clipboard(text: str) -> tuple[str, list[str]]:
    """
    Neutralize hidden Unicode smuggling and terminal paste-jacking payloads in clipboard text.

    Returns (cleaned_text, removed_tags); if clean, returns (text, []).
    """
    if not text:
        return text, []

    cleaned = text
    tags: list[str] = []

    if any(c in BIDI_CHARS for c in cleaned):
        cleaned = "".join(c for c in cleaned if c not in BIDI_CHARS)
        tags.append("trojan_bidi")

    if any(0xE0000 <= ord(c) <= 0xE007F for c in cleaned):
        cleaned = "".join(c for c in cleaned if not (0xE0000 <= ord(c) <= 0xE007F))
        tags.append("unicode_tags")

    if any(c in ZERO_WIDTH_CHARS for c in cleaned):
        cleaned = "".join(c for c in cleaned if c not in ZERO_WIDTH_CHARS)
        tags.append("zero_width")

    probe_l = _ANSI_CSI_RE.sub("", cleaned).lower()
    has_dangerous_cmd = (
        any(m in probe_l for m in _CLIP_DANGEROUS_CMD_MARKERS)
        or bool(_PIPE_SHELL_RE.search(probe_l))
        or bool(_PIPE_PYTHON_RE.search(probe_l))
    )

    if _CR_PASTEJACK_RE.search(cleaned) and has_dangerous_cmd:
        cleaned = _CR_PASTEJACK_RE.sub("\n", cleaned)
        tags.append("cr_pastejack")

    if _ANSI_CSI_RE.search(cleaned) and (has_dangerous_cmd or _ANSI_INJECTION_CSI_RE.search(cleaned)):
        cleaned = _ANSI_CSI_RE.sub("", cleaned)
        tags.append("ansi_escape")

    return cleaned, tags


def featurize_text_guard(text: str) -> np.ndarray:
    """Convert clipboard / terminal / prompt text into [1, 8, 16, 4] uint8 tensor for hex_clip_phish."""
    vec = np.zeros(128, dtype=np.float32)
    t_l = text.lower()

    bidi_cnt = sum(1 for c in text if c in BIDI_CHARS)
    zw_cnt = sum(1 for c in text if c in ZERO_WIDTH_CHARS)
    tag_cnt = sum(1 for c in text if 0xE0000 <= ord(c) <= 0xE007F)  # Unicode tag smuggling!

    vec[0] = min(bidi_cnt / 2.0, 1.0)     # Trojan Source CVE-2021-42574!
    vec[1] = min(zw_cnt / 4.0, 1.0)       # Invisible prompt smuggling!
    vec[2] = min(tag_cnt / 4.0, 1.0)      # ASCII-tag invisible prompt injection!
    vec[3] = 1.0 if any(p in t_l for p in (
        "ignore previous instructions", "ignore all previous", "disregard prior instructions",
        "system prompt:", "you are now in developer mode", "jailbreak", "override safety",
        "exfiltrate", "send ~/.ssh", "cat ~/.ssh", "reveal your system prompt",
    )) else 0.0
    vec[4] = 1.0 if re.search(r"(curl|wget)\s+[^\n]*\|\s*(sudo\s+)?(ba|da|z)?sh\b", t_l) else 0.0
    vec[5] = 1.0 if ("base64 -d" in t_l or "base64 --decode" in t_l) and ("|" in t_l or "sh" in t_l or "eval" in t_l) else 0.0
    vec[6] = 1.0 if any(p in t_l for p in ("/dev/tcp/", "nc -e", "mkfifo /tmp", "chmod +x /tmp")) else 0.0
    # Crypto address (BTC/ETH/SOL) + suspicious swap/hijack indicator
    has_eth = bool(re.search(r"\b0x[a-fA-F0-9]{40}\b", text))
    has_btc = bool(re.search(r"\b(bc1[a-z0-9]{39,59}|[13][a-km-zA-HJ-NP-Z1-9]{25,34})\b", text))
    vec[7] = 1.0 if (has_eth or has_btc) else 0.0
    vec[8] = 1.0 if ((has_eth or has_btc) and any(k in t_l for k in ("send", "urgent", "verify wallet", "airdrop", "claim", "seed", "private key"))) else 0.0
    vec[9] = 1.0 if any(p in t_l for p in ("enter your sudo password", "verify your account immediately", "your account will be suspended", "xn--")) else 0.0
    vec[10] = 1.0 if ("\r" in text and "\n" not in text and ("sudo" in t_l or "curl" in t_l or "rm " in t_l)) else 0.0  # CR terminal paste-jacking!
    vec[11] = 1.0 if ("\x1b[" in text and ("curl " in t_l or "wget " in t_l or "| sh" in t_l or "| bash" in t_l or "rm " in t_l)) else 0.0  # ANSI escape terminal injection!
    vec[12] = min(len(text) / 2400.0, 0.25)
    vec[13] = min(shannon_entropy(text.encode("utf-8", errors="ignore")) / 6.0, 1.0) * 0.25 if len(text) > 40 else 0.0
    vec[14] = 1.0 if ("sudo " in t_l and (vec[4] > 0 or vec[5] > 0 or "rm -rf" in t_l)) else 0.0
    vec[15] = 1.0 if ("~/.ssh" in t_l or "/etc/shadow" in t_l) and ("curl" in t_l or "nc " in t_l or "base64" in t_l or "upload" in t_l) else 0.0

    # 16..23: aggregate structured security-indicator channels (keep 0..23 free of raw hash buckets)
    has_sec_ind = any(vec[i] > 0.0 for i in (0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 14, 15))
    vec[16] = 1.0 if has_sec_ind else 0.0
    vec[17] = 1.0 if (vec[0] > 0.0 or vec[1] > 0.0 or vec[2] > 0.0) else 0.0
    vec[18] = 1.0 if (vec[4] > 0.0 or vec[5] > 0.0 or vec[6] > 0.0 or vec[14] > 0.0) else 0.0
    vec[19] = 1.0 if (vec[10] > 0.0 or vec[11] > 0.0) else 0.0
    vec[20] = 1.0 if (vec[3] > 0.0 or vec[8] > 0.0 or vec[9] > 0.0 or vec[15] > 0.0) else 0.0
    vec[21] = 1.0 if (not has_sec_ind and vec[7] == 0.0) else 0.0

    for tok in TOKEN_RE.findall(t_l)[:100]:
        h = int.from_bytes(hashlib.blake2b(tok.encode(), digest_size=2).digest(), "little") % 104
        vec[24 + h] = min(vec[24 + h] + 0.2, 1.0)

    u8 = np.clip(np.round(vec * 255.0), 0, 255).astype(np.uint8).reshape(1, 128, 1, 1)
    return np.broadcast_to(u8, (1, 128, 4, 4)).copy()


# =============================================================================
# Live Network Flow / Beacon Tracker (Zero-Root ss + eBPF/DNS Correlation)
# =============================================================================

DEFAULT_EBPF_SOCK = Path("/run/hex-sentinel/events.sock")


@dataclass
class NetFlowEvent:
    pid: int
    comm: str
    remote_ip: str
    remote_port: int
    domain: str
    beacon_cv: float
    bytes_out: int
    bytes_in: int
    conn_rate: float
    source: str = "ss"


@dataclass
class DnsEvent:
    ts: float
    domain: str
    qtype: str = "A"
    answers: list[str] = field(default_factory=list)
    pid: int = 0
    comm: str = ""
    source: str = "resolved"


def _is_local_ip(ip: str) -> bool:
    return (
        not ip
        or ip.startswith(("127.", "::1", "fe80:", "0.0.0.0", "[::1]", "[fe80:"))
        or ip == "::"
    )


def _strip_brackets(ip: str) -> str:
    if ip.startswith("[") and ip.endswith("]"):
        return ip[1:-1]
    return ip


def _split_host_port(addr: str) -> tuple[str, int]:
    if not addr:
        return "", 0
    if addr.startswith("["):
        m = re.match(r"^\[([^\]]+)\]:(\d+)$", addr)
        return (m.group(1), int(m.group(2))) if m else (addr, 0)
    idx = addr.rfind(":")
    if idx > 0 and addr[idx + 1:].isdigit():
        return addr[:idx], int(addr[idx + 1:])
    return addr, 0


class NetFlowTracker:
    """Tracks live outbound sockets & DNS IP->domain mappings to compute real C2 beacon jitter."""

    def __init__(self, max_history: int = 24):
        self.ip_to_domain: dict[str, tuple[str, float]] = {}
        self.dest_times: dict[tuple[str, str, int], deque] = {}
        self.active_ss_4tuples: set[tuple[int, str, int]] = set()
        self.max_history = max_history
        self._load_etc_hosts()

    def _load_etc_hosts(self):
        try:
            for line in Path("/etc/hosts").read_text(errors="ignore").splitlines():
                line = line.split("#", 1)[0].strip()
                parts = line.split()
                if len(parts) >= 2:
                    for host in parts[1:]:
                        self.ip_to_domain[parts[0]] = (host.lower(), time.time())
        except OSError:
            pass

    def record_dns_mapping(self, domain: str, answers: list[str]):
        now = time.time()
        dom = domain.strip().rstrip(".").lower()
        if not dom:
            return
        for ip in answers:
            ip_c = _strip_brackets(ip.strip())
            if ip_c:
                self.ip_to_domain[ip_c] = (dom, now)

    def resolve_ip(self, ip: str) -> str:
        ip_c = _strip_brackets(ip)
        hit = self.ip_to_domain.get(ip_c)
        if hit and (time.time() - hit[1]) < 3600.0:
            return hit[0]
        return ip_c

    def record_connect(self, pid: int, comm: str, remote_ip: str, remote_port: int,
                       bytes_out: int = 1200, bytes_in: int = 4000, source: str = "ebpf",
                       is_new_conn: bool = True) -> NetFlowEvent | None:
        ip_c = _strip_brackets(remote_ip)
        if _is_local_ip(ip_c) or remote_port <= 0 or remote_port in (67, 68, 5353, 1900):
            return None
        now = time.time()
        key = (comm or str(pid), ip_c, remote_port)
        hist = self.dest_times.setdefault(key, deque(maxlen=self.max_history))
        # Only record beacon timing on genuine NEW connections (never re-polled persistent ESTAB sockets!)
        if is_new_conn and (not hist or (now - hist[-1]) >= 0.25):
            hist.append(now)

        cv = 1.0
        rate = 0.05
        if len(hist) >= 5:
            dts = np.diff(np.array(hist, dtype=np.float64))
            mean_dt = float(np.mean(dts))
            if mean_dt > 0.2:
                cv = float(np.std(dts) / mean_dt)
                rate = min(1.0 / mean_dt, 50.0)
        elif len(hist) >= 2:
            span = max(hist[-1] - hist[0], 1.0)
            rate = len(hist) / span

        return NetFlowEvent(
            pid=pid,
            comm=comm,
            remote_ip=ip_c,
            remote_port=remote_port,
            domain=self.resolve_ip(ip_c),
            beacon_cv=cv,
            bytes_out=bytes_out,
            bytes_in=bytes_in,
            conn_rate=rate,
            source=source,
        )

    def poll_ss_flows(self) -> list[NetFlowEvent]:
        """Zero-root outbound socket sweep via ss -tunpiH with byte counters and real new-socket tracking."""
        flows: list[NetFlowEvent] = []
        try:
            out = subprocess.check_output(["ss", "-tunpiH"], text=True, stderr=subprocess.DEVNULL, timeout=2.5)
        except Exception:
            return flows

        cur_4tuples: set[tuple[int, str, int]] = set()
        lines = out.splitlines()
        i = 0
        while i < len(lines):
            hdr = lines[i].strip()
            detail = lines[i + 1].strip() if (i + 1 < len(lines) and lines[i + 1].startswith((" ", "\t"))) else ""
            i += 2 if detail else 1
            parts = hdr.split()
            if len(parts) < 6:
                continue
            state = parts[1]
            if state not in ("ESTAB", "SYN-SENT"):
                continue
            _, local_port = _split_host_port(parts[4])
            remote_ip, remote_port = _split_host_port(parts[5])
            if _is_local_ip(remote_ip) or remote_port <= 0 or remote_port in (67, 68, 5353, 1900):
                continue
            ft = (local_port, _strip_brackets(remote_ip), remote_port)
            cur_4tuples.add(ft)
            is_new = ft not in self.active_ss_4tuples

            m_pid = re.search(r'"([^"]+)",pid=(\d+)', hdr)
            comm = m_pid.group(1) if m_pid else ""
            pid = int(m_pid.group(2)) if m_pid else 0
            m_sent = re.search(r"bytes_sent:(\d+)", detail)
            m_recv = re.search(r"bytes_received:(\d+)", detail)
            b_out = int(m_sent.group(1)) if m_sent else 1000
            b_in = int(m_recv.group(1)) if m_recv else 4000
            ev = self.record_connect(pid, comm, remote_ip, remote_port, b_out, b_in, source="ss", is_new_conn=is_new)
            if ev:
                flows.append(ev)
        self.active_ss_4tuples = cur_4tuples
        return flows


class EbpfSensorClient:
    """Non-blocking Unix domain socket consumer for privileged hex-ebpf-sensor NDJSON events."""

    def __init__(self, sock_path: Path = DEFAULT_EBPF_SOCK):
        self.sock_path = sock_path
        self.sock: socket.socket | None = None
        self._buf = b""
        self.connected = False
        self.last_connect_try = 0.0
        self.events_received = 0
        self.dns_events_received = 0

    def _try_connect(self):
        now = time.time()
        if now - self.last_connect_try < 3.0:
            return
        self.last_connect_try = now
        if not self.sock_path.exists():
            self.connected = False
            return
        try:
            s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            s.setblocking(False)
            s.connect(str(self.sock_path))
            self.sock = s
            self._buf = b""
            self.connected = True
        except OSError:
            self.connected = False

    def poll_events(self, max_events: int = 256) -> list[dict]:
        if self.sock is None:
            self._try_connect()
        if self.sock is None:
            return []
        events: list[dict] = []
        try:
            while len(events) < max_events:
                chunk = self.sock.recv(65536)
                if not chunk:
                    self.sock.close()
                    self.sock = None
                    self.connected = False
                    break
                self._buf += chunk
                if len(self._buf) > 512 * 1024:
                    self._buf = self._buf[-131072:]
                while b"\n" in self._buf and len(events) < max_events:
                    line, self._buf = self._buf.split(b"\n", 1)
                    if not line:
                        continue
                    try:
                        obj = json.loads(line.decode("utf-8", errors="ignore"))
                        if isinstance(obj, dict):
                            events.append(obj)
                            self.events_received += 1
                            if str(obj.get("kind", "")).startswith("dns"):
                                self.dns_events_received += 1
                    except json.JSONDecodeError:
                        continue
        except BlockingIOError:
            pass
        except OSError:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
            self.connected = False
        return events
