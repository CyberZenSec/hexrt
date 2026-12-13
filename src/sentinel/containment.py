#!/usr/bin/env python3
"""
containment.py — Safe Reversible Containment & Sandboxing Controller for hex-sentinel.

Provides:
  - Protected system/desktop/dev process allowlist (never freezes PID 1, kernel threads,
    core system/desktop daemons, terminals, browsers, or hex-sentinel itself).
  - ContainmentController:
      * Reversible SIGSTOP freeze + eBPF LSM `block_pid` over /run/hex-sentinel/control.sock
        (fail-open if control socket is absent) with persistent state JSON for Undo across restarts.
      * Reversible SIGCONT unfreeze + `unblock_pid` over control.sock.
      * Safe nftables IP block/unblock helper (gracefully reports unavailable if unprivileged).
      * Landlock ABI v11 wrapper invoking build/hex-sandbox on untrusted files/scripts.
  - Persistent Guard Mode configuration helpers (`guard_mode.json`).
"""
from __future__ import annotations

import ipaddress
import json
import os
import shutil
import signal
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Optional

DEFAULT_CONTROL_SOCK = Path("/run/hex-sentinel/control.sock")
HEX_SANDBOX_BIN = Path("/opt/hexrt/build/hex-sandbox")

# Protected system, desktop, terminal, browser, and sentinel comms that MUST NEVER be frozen.
PROTECTED_COMMS: frozenset[str] = frozenset({
    # Core init / systemd / OS services
    "init",
    "systemd",
    "systemd-journald",
    "systemd-udevd",
    "systemd-logind",
    "systemd-resolved",
    "systemd-timesyncd",
    "systemd-networkd",
    "dbus-daemon",
    "dbus-broker",
    "dbus-broker-launch",
    "polkitd",
    "sshd",
    "sudo",
    "su",
    "login",
    "agetty",
    "seatd",
    "greetd",
    "sddm",
    "gdm",
    "NetworkManager",
    "wpa_supplicant",
    "iwd",
    "tailscaled",
    "bluetoothd",
    "upowerd",
    "udisksd",
    # Desktop compositor, shell, audio, portals
    "Hyprland",
    "hyprland",
    "Xwayland",
    "quickshell",
    "waybar",
    "pipewire",
    "pipewire-pulse",
    "wireplumber",
    "xdg-desktop-portal",
    "xdg-desktop-portal-hyprland",
    "xdg-desktop-portal-gtk",
    "swaybg",
    "swww-daemon",
    "mako",
    "dunst",
    "wl-paste",
    "wl-copy",
    "hyprlock",
    "hypridle",
    # Shells, terminals, editors, system monitors
    "bash",
    "zsh",
    "fish",
    "dash",
    "ghostty",
    "alacritty",
    "kitty",
    "foot",
    "tmux",
    "screen",
    "btop",
    "htop",
    "nvim",
    "vim",
    # Browsers & desktop apps
    "chrome",
    "chromium",
    "firefox",
    "brave",
    "vivaldi-bin",
    "zen-bin",
    "electron",
    "code",
    "t3code",
    "antigravity",
    "agy",
    "claude",
    "codex",
    "opencode",
    "pi",
    "cursor",
    "windsurf",
    "zed",
    "language_server",
    "superwhisper",
    "omini",
    "llama-server",
    "obsidian",
    # Auth / key agents & sentinel itself
    "ssh-agent",
    "gpg-agent",
    "gnome-keyring-daemon",
    "hex-ebpf-sensor",
    "hex-sentinel",
})

_PROTECTED_COMMS_LOWER: frozenset[str] = frozenset(c.lower() for c in PROTECTED_COMMS)
_SELF_CMDLINE_MARKERS: tuple[str, ...] = ("hex-sentinel", "hex-ebpf-sensor")


def _default_state_dir() -> Path:
    cand = Path.home() / ".cache" / "hexrt"
    try:
        cand.mkdir(parents=True, exist_ok=True)
        return cand
    except OSError:
        fb = Path("/opt/hexrt/build/sentinel_state")
        fb.mkdir(parents=True, exist_ok=True)
        return fb


def _read_proc_comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text(errors="ignore").strip()
    except OSError:
        return ""


def _read_proc_cmdline(pid: int) -> str:
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
        return raw.replace(b"\x00", b" ").decode("utf-8", errors="ignore").strip()
    except OSError:
        return ""


def _read_proc_ppid(pid: int) -> int:
    try:
        for line in Path(f"/proc/{pid}/status").read_text(errors="ignore").splitlines():
            if line.startswith("PPid:"):
                return int(line.split(":", 1)[1].strip())
    except (OSError, ValueError):
        pass
    return -1


def _pid_alive(pid: int) -> bool:
    """Return True if PID exists in /proc and is not a reaped/zombie process."""
    pdir = Path(f"/proc/{pid}")
    if not pdir.exists():
        return False
    try:
        stat_txt = (pdir / "stat").read_text(errors="ignore")
        rparen = stat_txt.rfind(")")
        if rparen != -1:
            fields = stat_txt[rparen + 1 :].split()
            if fields and fields[0] in ("Z", "X", "x"):
                return False
    except OSError:
        return False
    return True


def is_protected_process(pid: int, comm: str = "") -> tuple[bool, str]:
    """Return (True, reason) if PID/comm is protected and must NEVER be frozen."""
    try:
        pid_i = int(pid)
    except (TypeError, ValueError):
        return True, "invalid_pid"

    if pid_i <= 1:
        return True, "protected_pid_init"
    if pid_i == 2:
        return True, "protected_kthreadd"
    if pid_i == os.getpid():
        return True, "protected_self_pid"
    if pid_i == os.getppid():
        return True, "protected_parent_pid"

    comm_c = (comm or "").strip()
    if comm_c and comm_c.lower() in _PROTECTED_COMMS_LOWER:
        return True, f"protected_comm:{comm_c}"

    proc_comm = _read_proc_comm(pid_i)
    if proc_comm and proc_comm.lower() in _PROTECTED_COMMS_LOWER:
        return True, f"protected_comm:{proc_comm}"

    ppid = _read_proc_ppid(pid_i)
    if ppid == 2:
        return True, "protected_kernel_thread"

    cmdline = _read_proc_cmdline(pid_i)
    if cmdline:
        cmd_l = cmdline.lower()
        for marker in _SELF_CMDLINE_MARKERS:
            if marker in cmd_l:
                return True, f"protected_sentinel:{marker}"

    return False, ""


def load_guard_mode(state_dir: Path) -> bool:
    """Load persistent reversible Guard Mode flag from state_dir/guard_mode.json."""
    cfg = state_dir / "guard_mode.json"
    if not cfg.exists():
        return False
    try:
        data = json.loads(cfg.read_text())
        if isinstance(data, dict):
            return bool(data.get("guard_mode", False))
    except (OSError, json.JSONDecodeError):
        pass
    return False


def save_guard_mode(state_dir: Path, enabled: bool) -> dict:
    """Persist reversible Guard Mode flag atomically to state_dir/guard_mode.json."""
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = state_dir / "guard_mode.json"
    payload = {
        "guard_mode": bool(enabled),
        "updated_at": round(time.time(), 3),
    }
    tmp = cfg.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(cfg)
    return payload


def load_auto_clip(state_dir: Path) -> bool:
    """Load persistent Wayland auto-sanitize clipboard flag from state_dir/auto_clip.json."""
    cfg = state_dir / "auto_clip.json"
    if not cfg.exists():
        return False
    try:
        data = json.loads(cfg.read_text())
        if isinstance(data, dict):
            return bool(data.get("auto_clip", False))
    except (OSError, json.JSONDecodeError):
        pass
    return False


def save_auto_clip(state_dir: Path, enabled: bool) -> dict:
    """Persist Wayland auto-sanitize clipboard flag atomically to state_dir/auto_clip.json."""
    state_dir.mkdir(parents=True, exist_ok=True)
    cfg = state_dir / "auto_clip.json"
    payload = {
        "auto_clip": bool(enabled),
        "updated_at": round(time.time(), 3),
    }
    tmp = cfg.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2))
    tmp.replace(cfg)
    return payload


class ContainmentController:
    """Reversible process freeze/unfreeze, eBPF control socket client, nftables & Landlock helper."""

    def __init__(
        self,
        control_sock: Path = DEFAULT_CONTROL_SOCK,
        state_file: Optional[Path] = None,
        sandbox_bin: Path = HEX_SANDBOX_BIN,
    ):
        self.control_sock = Path(control_sock)
        self.state_file = Path(state_file) if state_file is not None else (_default_state_dir() / "frozen_pids.json")
        self.sandbox_bin = Path(sandbox_bin)
        self._lock = threading.RLock()

    def _load_state(self) -> dict[str, dict]:
        if not self.state_file.exists():
            return {}
        try:
            data = json.loads(self.state_file.read_text())
            if isinstance(data, dict):
                return {str(k): v for k, v in data.items() if isinstance(v, dict)}
        except (OSError, json.JSONDecodeError):
            pass
        return {}

    def _save_state(self, records: dict[str, dict]) -> None:
        self.state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(records, indent=2))
        tmp.replace(self.state_file)

    def _send_control(self, payload: dict, timeout: float = 1.5) -> dict:
        """Send a single-line JSON command to hex-ebpf-sensor's control.sock (fail-open if absent)."""
        if not self.control_sock.exists():
            return {"ok": False, "reason": "control_sock_absent"}
        sock: Optional[socket.socket] = None
        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.settimeout(timeout)
            sock.connect(str(self.control_sock))
            msg = (json.dumps(payload, separators=(",", ":")) + "\n").encode("utf-8")
            sock.sendall(msg)
            buf = b""
            while b"\n" not in buf and len(buf) < 65536:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
            line = buf.split(b"\n", 1)[0].decode("utf-8", errors="ignore").strip()
            if not line:
                return {"ok": False, "reason": "empty_control_reply"}
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                return parsed
            return {"ok": False, "reason": "non_dict_control_reply"}
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            return {"ok": False, "reason": f"control_error:{exc.__class__.__name__}"}
        finally:
            if sock is not None:
                try:
                    sock.close()
                except OSError:
                    pass

    def freeze_pid(self, pid: int, reason: str = "", comm: str = "", ttl_s: int = 900) -> dict:
        """
        Safely freeze a non-protected PID with SIGSTOP + optional eBPF LSM block_pid.
        Persists frozen metadata to state_file so Undo/unfreeze works across daemon restarts.
        """
        try:
            pid_i = int(pid)
            ttl_i = max(1, int(ttl_s))
        except (TypeError, ValueError):
            return {"ok": False, "pid": pid, "reason": "invalid_arguments", "protected": False}

        resolved_comm = (comm or "").strip() or _read_proc_comm(pid_i)
        protected, prot_reason = is_protected_process(pid_i, resolved_comm)
        if protected:
            return {
                "ok": False,
                "pid": pid_i,
                "comm": resolved_comm,
                "reason": prot_reason,
                "protected": True,
            }

        try:
            os.kill(pid_i, signal.SIGSTOP)
        except ProcessLookupError:
            return {
                "ok": False,
                "pid": pid_i,
                "comm": resolved_comm,
                "reason": "no_such_process",
                "protected": False,
            }
        except PermissionError:
            return {
                "ok": False,
                "pid": pid_i,
                "comm": resolved_comm,
                "reason": "permission_denied",
                "protected": False,
            }
        except OSError as exc:
            return {
                "ok": False,
                "pid": pid_i,
                "comm": resolved_comm,
                "reason": f"sigstop_failed:{exc.errno}",
                "protected": False,
            }

        ctrl = self._send_control({"cmd": "block_pid", "pid": pid_i, "ttl_s": ttl_i})
        ebpf_blocked = bool(ctrl.get("ok", False))

        record = {
            "pid": pid_i,
            "comm": resolved_comm,
            "reason": str(reason)[:300],
            "frozen_at": round(time.time(), 3),
            "ttl_s": ttl_i,
            "ebpf_blocked": ebpf_blocked,
        }
        with self._lock:
            records = self._load_state()
            records[str(pid_i)] = record
            self._save_state(records)

        return {
            "ok": True,
            "pid": pid_i,
            "comm": resolved_comm,
            "action": "SIGSTOP_frozen",
            "reason": record["reason"],
            "ttl_s": ttl_i,
            "ebpf_blocked": ebpf_blocked,
            "control": ctrl,
            "protected": False,
        }

    def unfreeze_pid(self, pid: int) -> dict:
        """Resume a frozen PID with SIGCONT + eBPF LSM unblock_pid and remove from state JSON."""
        try:
            pid_i = int(pid)
        except (TypeError, ValueError):
            return {"ok": False, "pid": pid, "reason": "invalid_pid"}

        if pid_i <= 1:
            return {"ok": False, "pid": pid_i, "reason": "invalid_pid"}

        ctrl = self._send_control({"cmd": "unblock_pid", "pid": pid_i})
        ebpf_unblocked = bool(ctrl.get("ok", False))

        sigcont_ok = False
        sigcont_err = ""
        try:
            os.kill(pid_i, signal.SIGCONT)
            sigcont_ok = True
        except ProcessLookupError:
            sigcont_err = "no_such_process"
        except PermissionError:
            return {
                "ok": False,
                "pid": pid_i,
                "reason": "permission_denied",
                "sigcont_ok": False,
                "ebpf_unblocked": ebpf_unblocked,
                "control": ctrl,
            }
        except OSError as exc:
            sigcont_err = f"sigcont_failed:{exc.errno}"

        was_tracked = False
        with self._lock:
            records = self._load_state()
            if str(pid_i) in records:
                records.pop(str(pid_i), None)
                self._save_state(records)
                was_tracked = True

        if sigcont_ok:
            return {
                "ok": True,
                "pid": pid_i,
                "action": "SIGCONT_unfrozen",
                "sigcont_ok": True,
                "ebpf_unblocked": ebpf_unblocked,
                "control": ctrl,
            }
        if was_tracked:
            return {
                "ok": True,
                "pid": pid_i,
                "action": "pruned_dead_pid",
                "sigcont_ok": False,
                "reason": sigcont_err,
                "ebpf_unblocked": ebpf_unblocked,
                "control": ctrl,
            }
        return {
            "ok": False,
            "pid": pid_i,
            "reason": sigcont_err or "not_found",
            "sigcont_ok": False,
            "ebpf_unblocked": ebpf_unblocked,
            "control": ctrl,
        }

    def list_frozen(self) -> list[dict]:
        """Return currently frozen process records, auto-pruning dead PIDs no longer in /proc."""
        with self._lock:
            records = self._load_state()
            alive: dict[str, dict] = {}
            changed = False
            for k, rec in records.items():
                try:
                    pid_i = int(rec.get("pid", k))
                except (TypeError, ValueError):
                    changed = True
                    continue
                if _pid_alive(pid_i):
                    alive[str(pid_i)] = rec
                else:
                    changed = True
            if changed:
                self._save_state(alive)
            return sorted(alive.values(), key=lambda r: float(r.get("frozen_at", 0.0)), reverse=True)

    def frozen_pid_list(self) -> list[int]:
        """Return sorted list of currently alive frozen PIDs."""
        return [int(r["pid"]) for r in self.list_frozen()]

    def list_ebpf_blocked(self) -> dict:
        """Query eBPF sensor control socket for currently blocked PIDs."""
        return self._send_control({"cmd": "list_blocked"})

    @staticmethod
    def check_protected_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> tuple[bool, str]:
        """Return (True, reason) for IPs that must NEVER be blocked (loopback, LAN, Tailscale, DNS)."""
        if ip_obj.is_loopback:
            return True, "protected_loopback_ip"
        if (
            ip_obj.is_private
            or ip_obj.is_link_local
            or ip_obj.is_multicast
            or ip_obj.is_unspecified
            or ip_obj.is_reserved
        ):
            # Note: Python considers RFC 5737 TEST-NET-2 (198.51.100.0/24) private/reserved on 3.12+;
            # allow TEST-NET-2 specifically for safe live self-drills while blocking all real LAN/CGNAT.
            test_net_2 = ipaddress.ip_network("198.51.100.0/24")
            if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in test_net_2:
                return False, ""
            return True, "protected_private_or_special_ip"
        if isinstance(ip_obj, ipaddress.IPv4Address) and ip_obj in ipaddress.ip_network("100.64.0.0/10"):
            return True, "protected_private_or_special_ip"
        if str(ip_obj) in (
            "1.1.1.1", "1.0.0.1", "8.8.8.8", "8.8.4.4", "9.9.9.9",
            "149.112.112.112", "208.67.222.222", "208.67.220.220",
            "2606:4700:4700::1111", "2606:4700:4700::1001",
            "2001:4860:4860::8888", "2001:4860:4860::8844",
        ):
            return True, "protected_dns_resolver_ip"
        return False, ""

    def list_blocked_ips(self) -> dict:
        """Query privileged sensor control socket for currently nft-blocked C2 IPs."""
        if self.control_sock.exists():
            ctrl = self._send_control({"cmd": "list_blocked_ips"})
            if ctrl.get("ok"):
                return {"ok": True, "ips": list(ctrl.get("ips") or []), "via": "control_sock"}
        return {"ok": False, "ips": [], "reason": "control_sock_unavailable"}

    def _check_nft_table(self) -> tuple[bool, str]:
        if not shutil.which("nft"):
            return False, "nft_not_installed"
        try:
            res = subprocess.run(
                ["nft", "list", "table", "inet", "hex_sentinel"],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if res.returncode != 0:
                detail = (res.stderr or res.stdout or "").strip()[:200]
                return False, f"nft_unavailable:{detail or 'table_missing_or_unprivileged'}"
            return True, ""
        except (OSError, subprocess.SubprocessError) as exc:
            return False, f"nft_error:{exc.__class__.__name__}"

    def block_ip_nft(self, ip: str, ttl_s: int = 900) -> dict:
        """Safely add a public C2 IP to nftables `inet hex_sentinel` via sensor control socket or direct nft."""
        try:
            ip_obj = ipaddress.ip_address(ip.strip().strip("[]"))
        except ValueError:
            return {"ok": False, "ip": ip, "reason": "invalid_ip"}
        prot, prot_reason = self.check_protected_ip(ip_obj)
        if prot:
            return {"ok": False, "ip": str(ip_obj), "reason": prot_reason}

        ttl_i = max(1, min(86400, int(ttl_s)))
        set_name = "blocked_v4" if isinstance(ip_obj, ipaddress.IPv4Address) else "blocked_v6"

        # Preferred least-privilege path: delegate via SO_PEERCRED root sensor control.sock
        if self.control_sock.exists():
            ctrl = self._send_control({"cmd": "block_ip", "ip": str(ip_obj), "ttl_s": ttl_i})
            if ctrl.get("ok"):
                return {
                    "ok": True,
                    "ip": str(ip_obj),
                    "ttl_s": int(ctrl.get("ttl_s", ttl_i)),
                    "set": str(ctrl.get("set", set_name)),
                    "via": "control_sock",
                }
            if ctrl.get("error") and ctrl.get("error") != "invalid_command":
                return {"ok": False, "ip": str(ip_obj), "reason": str(ctrl["error"]), "via": "control_sock"}

        ok, reason = self._check_nft_table()
        if not ok:
            return {"ok": False, "ip": str(ip_obj), "reason": reason}

        elem = f"{{ {ip_obj} timeout {ttl_i}s }}"
        try:
            res = subprocess.run(
                ["nft", "add", "element", "inet", "hex_sentinel", set_name, elem],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if res.returncode == 0:
                return {"ok": True, "ip": str(ip_obj), "ttl_s": ttl_i, "set": set_name, "via": "nft_direct"}
            return {
                "ok": False,
                "ip": str(ip_obj),
                "reason": "nft_add_failed",
                "detail": (res.stderr or res.stdout or "").strip()[:200],
            }
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "ip": str(ip_obj), "reason": f"nft_error:{exc.__class__.__name__}"}

    def unblock_ip_nft(self, ip: str) -> dict:
        """Safely remove an IP from nftables `inet hex_sentinel` via sensor control socket or direct nft."""
        try:
            ip_obj = ipaddress.ip_address(ip.strip().strip("[]"))
        except ValueError:
            return {"ok": False, "ip": ip, "reason": "invalid_ip"}
        prot, prot_reason = self.check_protected_ip(ip_obj)
        if prot:
            return {"ok": False, "ip": str(ip_obj), "reason": prot_reason}

        set_name = "blocked_v4" if isinstance(ip_obj, ipaddress.IPv4Address) else "blocked_v6"

        if self.control_sock.exists():
            ctrl = self._send_control({"cmd": "unblock_ip", "ip": str(ip_obj)})
            if ctrl.get("ok"):
                return {
                    "ok": True,
                    "ip": str(ip_obj),
                    "set": str(ctrl.get("set", set_name)),
                    "via": "control_sock",
                }
            if ctrl.get("error") and ctrl.get("error") != "invalid_command":
                return {"ok": False, "ip": str(ip_obj), "reason": str(ctrl["error"]), "via": "control_sock"}

        ok, reason = self._check_nft_table()
        if not ok:
            return {"ok": False, "ip": str(ip_obj), "reason": reason}

        elem = f"{{ {ip_obj} }}"
        try:
            res = subprocess.run(
                ["nft", "delete", "element", "inet", "hex_sentinel", set_name, elem],
                capture_output=True,
                text=True,
                timeout=3.0,
                check=False,
            )
            if res.returncode == 0:
                return {"ok": True, "ip": str(ip_obj), "set": set_name, "via": "nft_direct"}
            return {
                "ok": False,
                "ip": str(ip_obj),
                "reason": "nft_delete_failed",
                "detail": (res.stderr or res.stdout or "").strip()[:200],
            }
        except (OSError, subprocess.SubprocessError) as exc:
            return {"ok": False, "ip": str(ip_obj), "reason": f"nft_error:{exc.__class__.__name__}"}

    def run_in_sandbox(
        self,
        target: Path,
        extra_args: Optional[list[str]] = None,
        net_block: bool = True,
        rw_dirs: Optional[list[Path]] = None,
    ) -> int:
        """
        Execute an untrusted script or binary inside Linux Landlock (build/hex-sandbox),
        denying $HOME credential access and optionally blocking TCP network syscalls.
        """
        if not self.sandbox_bin.exists():
            raise FileNotFoundError(f"hex-sandbox binary not found at {self.sandbox_bin}")
        target_p = Path(target).expanduser().resolve()
        if not target_p.exists():
            raise FileNotFoundError(f"Target not found: {target_p}")

        args_list = list(extra_args) if extra_args else []
        if os.access(target_p, os.X_OK):
            exec_cmd = [str(target_p), *args_list]
        else:
            suf = target_p.suffix.lower()
            if suf == ".py":
                exec_cmd = ["/usr/bin/python3", str(target_p), *args_list]
            elif suf == ".sh":
                exec_cmd = ["/bin/sh", str(target_p), *args_list]
            elif suf in (".bash",):
                exec_cmd = ["/bin/bash", str(target_p), *args_list]
            elif suf in (".js", ".mjs"):
                node_bin = shutil.which("node") or "/usr/bin/node"
                exec_cmd = [node_bin, str(target_p), *args_list]
            else:
                exec_cmd = [str(target_p), *args_list]

        cmd: list[str] = [str(self.sandbox_bin)]
        if net_block:
            cmd.append("--net-block")
        # Allow reading/executing ONLY the specific target file (never all of $HOME or ~/Downloads)
        cmd.extend(["--allow-read", str(target_p)])

        scratch_ctx = None
        env = os.environ.copy()
        try:
            if rw_dirs:
                for d in rw_dirs:
                    cmd.extend(["--rw", str(Path(d).expanduser().resolve())])
            else:
                # Provide an isolated empty scratch dir so hex-sandbox does NOT open all of /tmp
                scratch_ctx = tempfile.TemporaryDirectory(prefix="hex_sandbox_rw_")
                cmd.extend(["--rw", scratch_ctx.name])
                env["TMPDIR"] = scratch_ctx.name
            cmd.append("--")
            cmd.extend(exec_cmd)

            res = subprocess.run(cmd, env=env, check=False)
            return int(res.returncode)
        finally:
            if scratch_ctx is not None:
                scratch_ctx.cleanup()
