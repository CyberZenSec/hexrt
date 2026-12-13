#!/usr/bin/env python3
"""
correlator.py — Bounded Multi-Step Kill-Chain Correlator & Agent Vault Guard for hex-sentinel

Maintains a bounded in-memory process-tree graph across real-time eBPF, /proc, network, DNS,
inotify file-drop, and clipboard telemetry to detect 7 high-precision multi-step attack chains
within a sliding correlation window while keeping false positives at zero on normal developer,
browser, and AI-coding-agent workflows.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import ipaddress
import os
from pathlib import Path
import re
import time
from typing import Any, Callable

try:
    from .sensors import is_private_or_tailscale_ip as _sensors_is_private_ip
except ImportError:
    try:
        from sensors import is_private_or_tailscale_ip as _sensors_is_private_ip
    except ImportError:
        _sensors_is_private_ip = None


# ---------------------------------------------------------------------------
# Process / Path Classification Tables
# ---------------------------------------------------------------------------

PKG_MANAGER_COMMS: frozenset[str] = frozenset({
    "npm", "npx", "pip", "pip3", "uv", "cargo", "yarn", "pnpm", "bun", "gem",
})

AI_AGENT_COMMS: frozenset[str] = frozenset({
    "opencode", "claude", "codex", "antigravity", "agy", "t3code", "cursor", "aider", "mcp-server",
})

CONTAINER_RUNTIME_COMMS: frozenset[str] = frozenset({
    "podman", "(podman)", "conmon", "crun", "runc", "buildah", "skopeo",
    "docker", "dockerd", "containerd", "containerd-shim", "bwrap", "flatpak",
    "netavark", "aardvark-dns", "slirp4netns", "fuse-overlayfs",
})

BROWSER_COMMS: frozenset[str] = frozenset({
    "chrome", "chromium", "firefox", "firefox-bin", "brave", "brave-browser",
    "vivaldi-bin", "zen-bin", "google-chrome",
})

ELECTRON_APP_COMMS: frozenset[str] = frozenset({
    "t3code", "electron", "code", "obsidian", "discord", "slack", "vesktop",
    "antigravity", "cursor",
})

ELECTRON_HELPER_COMMS: frozenset[str] = frozenset({
    "chrome_iothread", "networkservice", "threadpoolforeg", "threadpoolsingl",
    "compositor", "compositortilew", "chrome_childio", "chrome_childiot", "vizcompositorth",
    "videoframecompo", "sharedworker th", "dedicatedworker", "serviceworker t",
    "gpu-process", "zygote", "audioinputdevic", "chromesync",
})

SHELL_COMMS: frozenset[str] = frozenset({
    "sh", "bash", "zsh", "dash", "fish", "ash", "ksh",
})

SCRIPT_INTERPRETER_COMMS: frozenset[str] = SHELL_COMMS | frozenset({
    "python", "python3", "perl", "ruby", "node", "bun", "deno", "php", "lua", "awk", "env",
})

# Universal desktop/session/init spawners that must NOT merge unrelated subtrees.
TREE_BOUNDARY_COMMS: frozenset[str] = frozenset({
    "systemd", "init", "s6-supervise", "supervisord", "dbus-daemon", "dbus-broker", "dbus-broker-lau",
    "uwsm", "start-hyprland", "(sd-pam)", "systemd-userwor",
    "sshd", "login", "greetd", "sddm", "gdm", "lightdm", "polkitd", "cron", "crond", "atd",
    "hyprland", "sway", "river", "kwin_wayland", "gnome-shell", "mutter", "i3",
    "waybar", "quickshell", "walker", "wofi", "rofi", "fuzzel", "dmenu",
    "xdg-desktop-portal", "xdg-desktop-portal-hyprland", "xdg-desktop-portal-gtk",
    "ghostty", "alacritty", "kitty", "foot", "wezterm", "wezterm-gui",
    "konsole", "gnome-terminal", "gnome-terminal-", "tmux", "tmux: server", "screen", "zellij",
})

# Trusted tools allowed to read their own credential material.
TRUSTED_SSH_COMMS: frozenset[str] = frozenset({
    "ssh", "ssh-agent", "ssh-add", "ssh-keygen", "scp", "sftp", "sshd",
    "git", "git-remote-http", "git-remote-https", "git-remote-ssh", "gh",
})

TRUSTED_GPG_COMMS: frozenset[str] = frozenset({
    "gpg", "gpg2", "gpg-agent", "gpgconf", "gpgsm", "dirmngr", "git",
})

TRUSTED_SHADOW_COMMS: frozenset[str] = frozenset({
    "sudo", "sshd", "polkitd", "login", "systemd", "systemd-tmpfile", "systemd-tmpfiles",
    "unix_chkpwd", "su", "passwd", "chpasswd",
})

TRUSTED_NPMRC_COMMS: frozenset[str] = frozenset({
    "npm", "npx", "yarn", "pnpm", "bun",
})

TRUSTED_CLOUD_CLI_COMMS: frozenset[str] = frozenset({
    "aws", "terraform", "tofu", "kubectl", "helm", "gcloud", "az",
})

# Trusted system-path text search binaries that skip NUL-byte binary files by default.
# Note: ack is excluded because its /proc/<pid>/exe is /usr/bin/perl.
TRUSTED_TEXT_SEARCH_COMMS: frozenset[str] = frozenset({
    "rg", "grep", "ag",
})

# Strictly binary SQLite browser vault filenames (excludes plaintext logins.json).
_BINARY_BROWSER_VAULT_FNAMES: frozenset[str] = frozenset({
    "cookies", "login data", "cookies.sqlite",
})

# hex_ebpf_sensor.c cmd_raw[512] truncates /proc/<pid>/cmdline at 511 bytes; fail closed near cap.
_MAX_TRUSTED_SEARCH_CMDLINE_LEN: int = 480

_SEARCH_DENY_CMDLINE_MARKERS: tuple[str, ...] = (
    "cookies",
    "login data",
    "logins.json",
    "google-chrome",
    "chromium",
    "mozilla",
    "firefox",
    "brave",
    "vivaldi",
    "microsoft-edge",
    "librewolf",
    ".ssh",
    ".aws",
    ".gnupg",
    "shadow",
    ".netrc",
    ".npmrc",
    "keyrings",
    ".kube",
)

_SEARCH_ZEN_RE = re.compile(r"(?:^|[\s/\\.'\"_-])\.?zen(?:$|[\s/\\'\"_-])")
_BROAD_HOME_RE = re.compile(r"^/home/[^/\s]+(?:/(?:\.config|\.local(?:/share)?|\.var))?$")
_BROAD_ROOT_HOME_RE = re.compile(r"^/root(?:/(?:\.config|\.local(?:/share)?))?$")
_BROAD_TILDE_RE = re.compile(r"^~(?:/(?:\.config|\.local(?:/share)?|\.var))?$")

_SEARCH_DENY_SHORT_FLAGS: dict[str, frozenset[str]] = {
    "rg": frozenset({"a", "u", "z", "E", "f", "L"}),
    "grep": frozenset({"a", "z", "U", "f"}),
    "ag": frozenset({"a", "u", "z", "f", "g", "G"}),
}

_SEARCH_VALUE_SHORT_FLAGS: dict[str, frozenset[str]] = {
    "rg": frozenset({"e", "g", "G", "d", "t", "T", "A", "B", "C", "m", "M", "j", "r"}),
    "grep": frozenset({"e", "m", "d", "D", "A", "B", "C"}),
    "ag": frozenset({"A", "B", "C", "m", "p"}),
}

_SEARCH_PATTERN_SHORT_FLAGS: frozenset[str] = frozenset({"e"})
_SEARCH_GLOB_SHORT_FLAGS: frozenset[str] = frozenset({"g"})

_SEARCH_DENY_LONG_FLAGS: frozenset[str] = frozenset({
    "--text",
    "--binary",
    "--unrestricted",
    "--no-ignore",
    "--no-ignore-dot",
    "--no-ignore-exclude",
    "--no-ignore-files",
    "--no-ignore-global",
    "--no-ignore-parent",
    "--no-ignore-vcs",
    "--null-data",
    "--encoding",
    "--pre",
    "--pre-glob",
    "--search-zip",
    "--search-binary",
    "--all-types",
    "--skip-vcs-ignores",
    "--in",
    "--in0",
    "--file",
    "--hostname-bin",
    "--follow",
    "--include",
    "--type-add",
    "--ignore-file",
    "--exclude-from",
})

_GREP_SAFE_BOOL_LONG_FLAGS: frozenset[str] = frozenset({
    "--extended-regexp",
    "--fixed-strings",
    "--basic-regexp",
    "--perl-regexp",
    "--ignore-case",
    "--no-ignore-case",
    "--word-regexp",
    "--line-regexp",
    "--no-messages",
    "--invert-match",
    "--line-number",
    "--line-buffered",
    "--byte-offset",
    "--with-filename",
    "--no-filename",
    "--only-matching",
    "--quiet",
    "--silent",
    "--recursive",
    "--dereference-recursive",
    "--files-without-match",
    "--files-with-matches",
    "--count",
    "--initial-tab",
    "--null",
    "--no-group-separator",
    "--color",
    "--colour",
})

_GREP_SAFE_VALUE_LONG_FLAGS: frozenset[str] = frozenset({
    "--regexp",
    "--max-count",
    "--before-context",
    "--after-context",
    "--context",
    "--exclude",
    "--exclude-dir",
    "--directories",
    "--devices",
    "--group-separator",
    "--label",
    "--color",
    "--colour",
})

_AG_SAFE_BOOL_LONG_FLAGS: frozenset[str] = frozenset({
    "--ignore-case",
    "--smart-case",
    "--case-sensitive",
    "--literal",
    "--word-regexp",
    "--invert-match",
    "--files-with-matches",
    "--files-without-matches",
    "--count",
    "--numbers",
    "--nonumbers",
    "--no-numbers",
    "--column",
    "--filename",
    "--nofilename",
    "--no-filename",
    "--heading",
    "--noheading",
    "--no-heading",
    "--break",
    "--nobreak",
    "--no-break",
    "--group",
    "--nogroup",
    "--no-group",
    "--color",
    "--nocolor",
    "--no-color",
    "--vimgrep",
    "--silent",
    "--stats",
    "--only-matching",
    "--print-long-lines",
})

_AG_SAFE_VALUE_LONG_FLAGS: frozenset[str] = frozenset({
    "--after",
    "--before",
    "--context",
    "--depth",
    "--ignore",
    "--ignore-dir",
    "--max-count",
    "--workers",
})

_SEARCH_VALUE_LONG_FLAGS: frozenset[str] = frozenset({
    "--regexp",
    "--glob",
    "--iglob",
    "--glob-not",
    "--max-depth",
    "--max-filesize",
    "--max-count",
    "--max-columns",
    "--after-context",
    "--before-context",
    "--context",
    "--type",
    "--type-not",
    "--threads",
    "--color",
    "--colour",
    "--colors",
    "--replace",
    "--sort",
    "--sortr",
    "--engine",
    "--directories",
    "--devices",
    "--exclude",
    "--exclude-dir",
    "--binary-files",
    "--label",
    "--context-separator",
    "--field-context-separator",
    "--field-match-separator",
    "--path-separator",
    "--hyperlink-format",
    "--dfa-size-limit",
    "--regex-size-limit",
    "--max-bytes",
    "--group-separator",
})

# Legitimate desktop/media/browser/graphics/service processes that routinely call memfd_create.
BENIGN_MEMFD_COMMS: frozenset[str] = (
    BROWSER_COMMS
    | ELECTRON_APP_COMMS
    | ELECTRON_HELPER_COMMS
    | CONTAINER_RUNTIME_COMMS
    | AI_AGENT_COMMS
    | frozenset({
        "hyprland", "sway", "river", "xwayland", "waybar", "quickshell",
        "pipewire", "pipewire-pulse", "wireplumber", "pulseaudio",
        "xdg-desktop-portal", "xdg-desktop-portal-hyprland", "xdg-desktop-portal-gtk", "xdg-document-po",
        "mako", "swaync", "wl-copy", "wl-paste", "walker", "rofi", "wofi", "fuzzel",
        "alacritty", "ghostty", "kitty", "foot", "wezterm", "wezterm-gui",
        "spotify", "mpv", "vlc", "ffmpeg", "obs", "mesa_shader_cac",
        "web content", "isolated web co", "rdd process", "socket process", "gpu process",
        "chrome_crashpad", "crashpad_handle", "systemd", "systemd-udevd", "dbus-daemon", "dbus-broker",
        "(environment-ge", "superwhisper", "superwhisper-in",
        "glycin-svg", "glycin-image-rs", "glycin-heif", "glycin-jxl",
        "qemu-system-x86", "qemu-system-aar",
    })
)

BENIGN_MEMFD_NAME_MARKERS: tuple[str, ...] = (
    "mesa", "wayland", "wl_shm", "wl-shm", "xwayland", "xshmfence", "xkb",
    "pipewire", "pw-", "pulseaudio", "pulse", "pa_shm", "pa-shm", "alsa", "jack",
    "chromium", "chrome", "mojo", "firefox", "mozilla", "gecko", "shared_memory", "shared-memory",
    "vulkan", "vk_", "freedreno", "turnip", "adreno", "radeonsi", "amdgpu", "iris",
    "dmabuf", "gbm", "dri", "shader", "gtk", "gdk", "qshm", "qt", "skia", "cairo",
    "pango", "libdecor", "ibus", "fcitx", "mutter", "hypr", "u_shm",
    "glycin", "stderr", "stdout", "anonopen", "environment-d-generator", "libffi", "v8", "wasm",
    "podman", "bwrap",
)

SELF_FD_REEXEC_COMMS: frozenset[str] = CONTAINER_RUNTIME_COMMS | frozenset({
    "superwhisper", "superwhisper-in", "systemd",
})

SENSITIVE_PTRACE_TARGETS: frozenset[str] = frozenset({
    "ssh-agent", "gpg-agent", "chrome", "chromium", "firefox", "firefox-bin",
    "brave", "brave-browser", "sudo", "sshd", "keepassxc",
    "gnome-keyring-d", "gnome-keyring-daemon", "kwalletd5", "kwalletd6",
    "1password", "bitwarden", "polkitd", "systemd-logind", "passwd", "su",
})

DEBUGGER_COMMS: frozenset[str] = frozenset({
    "gdb", "lldb", "strace", "ltrace", "rr", "valgrind", "rust-gdb", "rust-lldb",
    "dlv", "delve", "perf",
})

BROWSER_CRASH_HELPERS: frozenset[str] = frozenset({
    "chrome_crashpad", "crashpad_handle", "crashpad_handler", "breakpad",
})

# Trusted AI-agent sandbox supervisors re-exec'd via /proc/self/exe (comm="exe"),
# e.g. /usr/bin/agy exebox seccomp-unotify inspecting a descendant browser inside its own sandbox.
TRUSTED_SANDBOX_SUPERVISOR_EXES: dict[str, tuple[str, ...]] = {
    "agy": ("/usr/bin/agy",),
}

TRUSTED_KMOD_COMMS: frozenset[str] = frozenset({
    "modprobe", "systemd-udevd", "kmod", "systemd-modules", "systemd-modules-load",
    "ss", "ip", "nft", "iptables", "ip6tables", "xtables-nft-mul",
    "tailscaled", "networkmanager", "wpa_supplicant", "systemd-network", "bluetoothd",
}) | CONTAINER_RUNTIME_COMMS

BENIGN_KMOD_PREFIXES: tuple[str, ...] = (
    "fs-overlay", "overlay", "rtnl-link-", "net-pf-", "nf_tables", "nft-",
    "ipt_", "ip6t_", "xt_", "br_netfilter", "tun", "tap", "veth", "bridge",
    "wireguard", "nls_", "crypto-", "crc32c", "fuse", "vfat", "ext4", "btrfs",
    "xfs", "binfmt-", "char-major-", "block-major-", "tty-ldisc-", "tcp_",
)

NON_EXECUTABLE_DROP_EXTS: tuple[str, ...] = (
    ".tar.gz", ".tgz", ".tar.xz", ".txz", ".tar.bz2", ".tbz2", ".tar.zst", ".tar",
    ".zip", ".7z", ".rar", ".gz", ".xz", ".bz2", ".zst", ".iso", ".img",
    ".pdf", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".svg", ".mp4", ".mkv", ".mp3", ".wav",
    ".txt", ".md", ".json", ".yaml", ".yml", ".toml", ".csv", ".xml", ".html", ".log",
    ".raw", ".dat", ".npy", ".npz", ".onnx", ".gguf", ".pt", ".pth", ".sqlite", ".db",
    ".lock", ".pid", ".out", ".cache", ".bak",
)

_TRANSIENT_CC_SUFFIXES: tuple[str, ...] = (".s", ".o", ".res", ".ld", ".le")

_OTHER_BROWSER_PROFILE_MARKERS: tuple[str, ...] = (
    "/.config/google-chrome/", "/.config/google-chrome-beta/", "/.config/google-chrome-unstable/",
    "/.config/chromium/", "/.config/chromium-browser/",
    "/.mozilla/", "/.config/bravesoftware/", "/.config/vivaldi/", "/.zen/",
    "/.config/microsoft-edge/", "/.librewolf/", "/.config/opera/",
    "/google-chrome/", "/google-chrome-beta/", "/google-chrome-unstable/",
    "/chromium/", "/chromium-browser/",
    "/brave-browser/", "/bravesoftware/",
    "/vivaldi/", "/vivaldi-snapshot/",
    "/microsoft-edge/", "/microsoft-edge-beta/", "/microsoft-edge-dev/",
    "/opera/", "/opera-beta/", "/opera-developer/",
    "/thorium/", "/ungoogled-chromium/", "/iridium/",
)

_INSTALLED_BROWSER_EXE_PREFIXES: tuple[str, ...] = (
    "/opt/google/chrome/",
    "/opt/google/chrome-beta/",
    "/opt/google/chrome-unstable/",
    "/usr/lib/chromium/",
    "/usr/lib64/chromium/",
    "/usr/lib/chromium-browser/",
    "/usr/lib/firefox/",
    "/usr/lib64/firefox/",
    "/usr/lib/firefox-esr/",
    "/usr/lib/firefox-developer-edition/",
    "/opt/firefox/",
    "/opt/brave.com/brave/",
    "/usr/lib/brave-bin/",
    "/usr/lib/brave-browser/",
    "/opt/vivaldi/",
    "/opt/vivaldi-snapshot/",
    "/opt/zen-browser-bin/",
    "/usr/lib/zen-browser/",
    "/opt/zen/",
    "/opt/microsoft/msedge/",
    "/usr/lib/librewolf/",
    "/opt/opera/",
)

_INSTALLED_BROWSER_BIN_EXES: frozenset[str] = frozenset({
    "/usr/bin/chrome",
    "/usr/bin/google-chrome",
    "/usr/bin/google-chrome-stable",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
    "/usr/bin/firefox",
    "/usr/bin/firefox-bin",
    "/usr/bin/brave",
    "/usr/bin/brave-browser",
    "/usr/bin/vivaldi",
    "/usr/bin/vivaldi-bin",
    "/usr/bin/zen",
    "/usr/bin/zen-bin",
    "/usr/bin/zen-browser",
    "/usr/bin/librewolf",
    "/usr/bin/microsoft-edge",
    "/usr/bin/microsoft-edge-stable",
})

_INSTALLED_BROWSER_BASENAMES: frozenset[str] = BROWSER_COMMS | frozenset({
    "google-chrome-stable", "google-chrome-beta", "google-chrome-unstable",
    "chromium-browser", "firefox-esr", "brave-bin", "vivaldi",
    "zen", "zen-browser", "msedge", "microsoft-edge", "microsoft-edge-stable",
    "librewolf", "opera",
})

_BROWSER_PROFILE_OWNER_BY_MARKER: tuple[tuple[str, str], ...] = (
    ("/.config/google-chrome/", "chrome"),
    ("/.config/google-chrome-beta/", "chrome"),
    ("/.config/google-chrome-unstable/", "chrome"),
    ("/google-chrome/", "chrome"),
    ("/google-chrome-beta/", "chrome"),
    ("/google-chrome-unstable/", "chrome"),
    ("/.config/chromium/", "chromium"),
    ("/chromium/", "chromium"),
    ("/chromium-browser/", "chromium"),
    ("/.mozilla/", "firefox"),
    ("/.config/bravesoftware/", "brave"),
    ("/bravesoftware/", "brave"),
    ("/brave-browser/", "brave"),
    ("/.config/vivaldi/", "vivaldi"),
    ("/vivaldi/", "vivaldi"),
    ("/vivaldi-snapshot/", "vivaldi"),
    ("/.zen/", "zen"),
    ("/.config/microsoft-edge/", "edge"),
    ("/microsoft-edge/", "edge"),
    ("/microsoft-edge-beta/", "edge"),
    ("/microsoft-edge-dev/", "edge"),
    ("/.librewolf/", "librewolf"),
    ("/.config/opera/", "opera"),
    ("/opera/", "opera"),
)

_BROWSER_ROOT_EXACT_OR_DASH: tuple[str, ...] = (
    "google-chrome", "chromium", "brave-browser", "vivaldi",
    "microsoft-edge", "opera", "thorium",
)
_BROWSER_ROOT_EXACT: frozenset[str] = frozenset({
    "ungoogled-chromium", "iridium", "helium",
})


def _is_browser_root_dir(seg: str) -> bool:
    """Return True if `seg` is a known Chromium-family browser profile root directory name."""
    s = (seg or "").strip().lower()
    if not s:
        return False
    if s in _BROWSER_ROOT_EXACT:
        return True
    return any(s == root or s.startswith(f"{root}-") for root in _BROWSER_ROOT_EXACT_OR_DASH)


def _is_browser_vault_path_with_context(parts: list[str]) -> bool:
    """Validate that a >=3-component Cookies / Login Data path lives in a real browser or .config profile."""
    if len(parts) <= 2:
        return True
    parent = parts[-2]
    gp = parts[-3]
    ggp = parts[-4] if len(parts) >= 4 else ""
    if parent == "network":
        if (gp == "default" or gp.startswith("profile")) and _is_browser_root_dir(ggp):
            return True
        if _is_browser_root_dir(gp) or ggp == ".config":
            return True
        return False
    if parent == "default" or parent.startswith("profile"):
        return _is_browser_root_dir(gp) or ggp == ".config"
    return _is_browser_root_dir(parent) or gp == ".config"

_PRIVATE_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),  # Tailscale / RFC 6598 CGNAT
    ipaddress.ip_network("fc00::/7"),       # IPv6 ULA / Tailscale IPv6
)

_LOCAL_DOMAIN_SUFFIXES: tuple[str, ...] = (
    ".local", ".lan", ".home.arpa", ".internal", ".arpa", ".ts.net", ".localhost",
)

_HOST_PORT_RE = re.compile(
    r"(?:\[([0-9a-fA-F:]+)\]:(\d{1,5})|([a-zA-Z0-9.-]+):(\d{1,5}))"
)

_VAULT_CMDLINE_PATTERNS: tuple[tuple[str, str], ...] = (
    ("/.ssh/id_", "ssh"),
    ("~/.ssh/id_", "ssh"),
    (".ssh/id_rsa", "ssh"),
    (".ssh/id_ed25519", "ssh"),
    (".ssh/id_ecdsa", "ssh"),
    (".ssh/id_dsa", "ssh"),
    ("/.aws/credentials", "aws"),
    ("~/.aws/credentials", "aws"),
    (".aws/credentials", "aws"),
    ("/.gnupg/private-keys", "gnupg"),
    ("/.gnupg/secring", "gnupg"),
    ("~/.gnupg/private-keys", "gnupg"),
    ("/etc/shadow", "shadow"),
    ("login data", "browser"),
    ("cookies.sqlite", "browser"),
    ("logins.json", "browser"),
    (".config/google-chrome/default/cookies", "browser"),
    (".config/chromium/default/cookies", "browser"),
)

_PIP_VER_RE = re.compile(r"^pip3?(?:\.\d+)*$")

SUPPORTED_KINDS: frozenset[str] = frozenset({
    "exec", "cred_open", "connect", "dns", "dns_raw", "dns_resolved",
    "ptrace", "kmod", "memfd", "persist_write", "file_event", "clip",
})


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class ChainAlert:
    rule: str
    severity: str       # "warn" or "alert"
    score: float
    root_pid: int
    pid: int
    subject: str
    lineage: list[str]
    evidence: str
    events: list[str]


@dataclass
class RecordedEvent:
    ts: float
    kind: str
    pid: int
    comm: str
    detail: str
    score: float = 0.0
    ae_ratio: float = 0.0
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Node:
    pid: int
    ppid: int
    comm: str
    exe: str
    first_ts: float
    events_deque: deque[RecordedEvent] = field(default_factory=lambda: deque(maxlen=64))
    last_ts: float = 0.0
    cmdline: str = ""
    exec_comm: str = ""


@dataclass
class _FileDrop:
    ts: float
    path: str
    pid: int
    mask: str
    score: float


# ---------------------------------------------------------------------------
# Pure Helper Functions
# ---------------------------------------------------------------------------

def _norm_comm(comm: str) -> str:
    return (comm or "").strip().lower()


def _norm_path(path: str) -> str:
    p = (path or "").strip()
    if not p:
        return ""
    if p.startswith("~/"):
        p = os.path.expanduser(p)
    if p.startswith("/"):
        p = os.path.normpath(p)
    return p


def _is_tmp_or_memfd_exe(exe: str) -> bool:
    e = (exe or "").strip().lower()
    return (
        "memfd:" in e
        or e.startswith(("/tmp/", "/dev/shm/", "/var/tmp/"))
        or "/downloads/" in e
    )


def _is_pkg_manager(comm: str) -> bool:
    c = _norm_comm(comm)
    return c in PKG_MANAGER_COMMS or bool(_PIP_VER_RE.match(c))


def _is_ai_agent(node: Node) -> bool:
    c = _norm_comm(node.comm)
    if c in AI_AGENT_COMMS or c.startswith("mcp-server") or c.startswith("mcp_server"):
        return True
    if c in ("node", "python", "python3", "bun", "deno", "uvx", "npx"):
        cmd_l = (node.cmdline or "").lower()
        for tok in cmd_l.split():
            cleaned = tok.strip("'\"")
            if "@modelcontextprotocol/" in cleaned:
                return True
            for seg in cleaned.split("/"):
                if "mcp-server" in seg or "mcp_server" in seg:
                    return True
    return False


def _is_trusted_ai_agent_node(node: Node) -> bool:
    if node.exe and _is_tmp_or_memfd_exe(node.exe):
        return False
    return _is_ai_agent(node)


def _node_has_outbound_connect(node: Node) -> bool:
    return any(
        ev.kind == "connect" and _is_outbound_connect(ev.detail, ev.meta)
        for ev in node.events_deque
    )


def _is_installed_browser_exe(exe: str) -> bool:
    """
    Return True iff `exe` is a verified absolute system-installed browser binary
    under /opt/..., /usr/lib/..., /usr/lib64/..., or /usr/bin/<browser>.
    Rejects /home (including ~/.cache, ~/.local), /tmp, /dev/shm, memfd, deleted,
    relative, empty, and non-browser binaries (e.g. python3, curl, crashpad).
    """
    raw = (exe or "").strip()
    if not raw or not raw.startswith("/") or "(deleted)" in raw.lower() or _is_tmp_or_memfd_exe(raw):
        return False
    norm = _norm_path(raw)
    if norm in _INSTALLED_BROWSER_BIN_EXES:
        return True
    base = os.path.basename(norm).lower()
    if base not in _INSTALLED_BROWSER_BASENAMES:
        return False
    return any(norm.startswith(pfx) for pfx in _INSTALLED_BROWSER_EXE_PREFIXES)


def _browser_family_from_exe(exe: str) -> str:
    norm = _norm_path(exe).lower()
    base = os.path.basename(norm)
    if norm.startswith("/opt/google/chrome") or base in (
        "chrome", "google-chrome", "google-chrome-stable", "google-chrome-beta", "google-chrome-unstable",
    ):
        return "chrome"
    if "chromium" in norm:
        return "chromium"
    if "firefox" in norm:
        return "firefox"
    if "brave" in norm:
        return "brave"
    if "vivaldi" in norm:
        return "vivaldi"
    if "/zen" in norm or base in ("zen", "zen-bin", "zen-browser"):
        return "zen"
    if "msedge" in norm or "microsoft-edge" in norm:
        return "edge"
    if "librewolf" in norm:
        return "librewolf"
    if "opera" in norm:
        return "opera"
    return ""


def _is_foreign_browser_profile_path(exe: str, path: str) -> bool:
    """Return True if a browser is opening a path belonging to a DIFFERENT browser family."""
    p_l = (path or "").lower().replace("\\", "/")
    p_norm = "/" + p_l.lstrip("/")
    fam = _browser_family_from_exe(exe)
    for marker, owner in _BROWSER_PROFILE_OWNER_BY_MARKER:
        if marker in p_norm:
            return not fam or owner != fam
    return False


def _has_suspicious_browser_remote_debugging(cmdline: str) -> bool:
    """
    Return True if a browser cmdline enables CDP remote debugging
    (--remote-debugging-port / --remote-debugging-pipe) without explicitly
    confining --user-data-dir to an ephemeral /tmp, /var/tmp, or /dev/shm directory.
    """
    cmd = (cmdline or "").strip()
    if not cmd:
        return False
    cmd_l = cmd.lower()
    if "--remote-debugging-port" not in cmd_l and "--remote-debugging-pipe" not in cmd_l:
        return False
    tokens = cmd.split()
    user_data_dirs: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i].strip("'\"")
        tok_l = tok.lower()
        if tok_l.startswith("--user-data-dir="):
            user_data_dirs.append(tok.split("=", 1)[1].strip("'\""))
        elif tok_l == "--user-data-dir" and i + 1 < len(tokens):
            user_data_dirs.append(tokens[i + 1].strip("'\""))
            i += 1
        i += 1
    if not user_data_dirs:
        return True
    for d in user_data_dirs:
        if not d or not d.startswith("/"):
            return True
        if any(seg == ".." for seg in d.split("/")):
            return True
        if not _norm_path(d).startswith(("/tmp/", "/var/tmp/", "/dev/shm/")):
            return True
    return False


def _is_browser_comm(comm: str, exe: str = "") -> bool:
    if exe:
        return _is_installed_browser_exe(exe)
    return _norm_comm(comm) in BROWSER_COMMS


def _is_electron_comm(comm: str, exe: str = "", cmdline: str = "") -> bool:
    if exe and _is_tmp_or_memfd_exe(exe):
        return False
    c = _norm_comm(comm)
    if exe:
        raw_exe = exe.strip()
        if "(deleted)" in raw_exe.lower():
            return False
        norm = _norm_path(raw_exe)
        in_lib_opt = norm.startswith(("/usr/lib/", "/usr/lib64/", "/opt/"))
        in_sys = in_lib_opt or norm.startswith(("/usr/bin/", "/bin/"))
        base = os.path.basename(norm).lower()
        if in_sys and (base in ELECTRON_APP_COMMS or base.startswith("electron")):
            return True
        if in_lib_opt and c not in SCRIPT_INTERPRETER_COMMS and any(
            flag in (cmdline or "")
            for flag in (
                "--utility-sub-type=network.mojom.NetworkService",
                "--type=utility",
                "--type=renderer",
                "--type=gpu-process",
            )
        ):
            return True
        return False
    if c in ELECTRON_APP_COMMS or c.startswith("electron"):
        return True
    if c not in SCRIPT_INTERPRETER_COMMS and any(
        flag in (cmdline or "")
        for flag in (
            "--utility-sub-type=network.mojom.NetworkService",
            "--type=utility",
            "--type=renderer",
            "--type=gpu-process",
        )
    ):
        return True
    return False


def _is_private_or_local_ip(host: str) -> bool:
    h = (host or "").strip()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if "%" in h:
        h = h.split("%", 1)[0]
    if not h:
        return True
    try:
        ip = ipaddress.ip_address(h)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if ip.is_loopback or ip.is_link_local or ip.is_unspecified or ip.is_multicast:
        return True
    if _sensors_is_private_ip is not None:
        return bool(_sensors_is_private_ip(str(ip)))
    return any(ip in net for net in _PRIVATE_NETS)


def _is_loopback_host(host: str) -> bool:
    h = (host or "").strip().lower()
    if h.startswith("[") and h.endswith("]"):
        h = h[1:-1]
    if not h or h in ("localhost", "0.0.0.0", "::"):
        return True
    try:
        ip = ipaddress.ip_address(h.split("%", 1)[0])
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            ip = ip.ipv4_mapped
        return bool(ip.is_loopback or ip.is_unspecified)
    except ValueError:
        return h.endswith(".localhost")


def _extract_connect_target(detail: str, meta: dict[str, Any]) -> tuple[str, int]:
    """Return (host_or_ip, port) from meta and/or detail."""
    host = str(
        meta.get("dst_ip")
        or meta.get("remote_ip")
        or meta.get("ip")
        or meta.get("domain")
        or ""
    ).strip()
    port = int(meta.get("dport") or meta.get("remote_port") or meta.get("port") or 0)

    if not host and detail:
        d = detail.strip()
        if "->" in d:
            d = d.rsplit("->", 1)[1].strip().split()[0]
        m = _HOST_PORT_RE.search(d)
        if m:
            if m.group(1):
                host = m.group(1)
                port = port or int(m.group(2))
            else:
                host = m.group(3)
                port = port or int(m.group(4))
        else:
            tok = d.split()[0] if d.split() else ""
            host = tok.strip("[]")
    if host.startswith("[") and host.endswith("]"):
        host = host[1:-1]
    return host, port


def _is_public_connect(detail: str, meta: dict[str, Any]) -> bool:
    """Return True iff target is an outbound public (non-RFC1918, non-Tailscale, non-local) host/IP."""
    host, _ = _extract_connect_target(detail, meta)
    if not host:
        return False
    h_l = host.lower().rstrip(".")
    if h_l in ("localhost", "0.0.0.0", "::"):
        return False
    try:
        ipaddress.ip_address(h_l.split("%", 1)[0])
        return not _is_private_or_local_ip(h_l)
    except ValueError:
        if any(h_l.endswith(sfx) for sfx in _LOCAL_DOMAIN_SUFFIXES):
            return False
        return "." in h_l


def _is_outbound_connect(detail: str, meta: dict[str, Any]) -> bool:
    """Return True for any non-loopback outbound connection."""
    host, _ = _extract_connect_target(detail, meta)
    if not host:
        return bool(detail or meta)
    return not _is_loopback_host(host)


def _classify_cred_path(path: str) -> str:
    """
    Classify a credential path into one of:
      'ssh_key', 'ssh_auth', 'aws', 'gnupg', 'shadow', 'browser', 'npmrc', 'netrc', 'other', ''
    Works for both full paths (/home/u/.ssh/id_ed25519) and eBPF pname/fname (.ssh/id_ed25519).
    """
    p = (path or "").strip().replace("\\", "/")
    if not p:
        return ""
    p_l = p.lower()
    parts = [seg for seg in p_l.split("/") if seg]
    if not parts:
        return ""
    fname = parts[-1]
    parent = parts[-2] if len(parts) >= 2 else ""

    if parent == ".ssh":
        if fname.startswith("id_") and not fname.endswith(".pub"):
            return "ssh_key"
        if fname == "authorized_keys":
            return "ssh_auth"
        return ""
    if parent == ".aws" and fname == "credentials":
        return "aws"
    if ".gnupg" in parts:
        return "gnupg"
    if fname == "shadow" and (parent == "etc" or p_l.endswith("/etc/shadow")):
        return "shadow"
    if fname in ("cookies.sqlite", "logins.json"):
        return "browser"
    if fname in ("login data", "cookies"):
        return "browser" if _is_browser_vault_path_with_context(parts) else ""
    if fname == ".npmrc":
        # Distinguish user-global ~/.npmrc (npm auth tokens) from repo-local project/.npmrc
        home_name = Path.home().name.lower()
        if (
            parent in ("", "~", "root", home_name)
            or (len(parts) == 3 and parts[0] == "home")
            or "/.config/npm/" in p_l
        ):
            return "npmrc"
        return ""
    if fname == ".netrc":
        return "netrc"
    if "keyrings" in parts or ".kube" in parts:
        return "other"
    if fname in (".bash_history", ".zsh_history"):
        return "other"
    return ""


def _is_vault_cred_category(cat: str) -> bool:
    """High-value vault categories guarded by agent_vault_guard."""
    return cat in ("ssh_key", "aws", "gnupg", "shadow", "browser")


def _is_broad_search_dir(raw_tok: str) -> bool:
    """Return True iff `raw_tok` is an explicit, broad absolute or ~/ directory walk root."""
    t = (raw_tok or "").strip().strip("'\"")
    if not t:
        return False
    if not (t.startswith("/") or t == "~" or t.startswith("~/")):
        return False
    if any(ch in t for ch in ("*", "?", "[", "]")):
        return False
    raw_parts = [seg for seg in t.split("/") if seg]
    if any(seg in (".", "..") for seg in raw_parts):
        return False
    norm = t.rstrip("/") or "/"
    if norm in ("/", "/home", "/etc", "/usr", "/usr/local", "/usr/share", "/opt", "/var"):
        return True
    if norm.startswith("/usr/share/"):
        return True
    if _BROAD_HOME_RE.match(norm) or _BROAD_ROOT_HOME_RE.match(norm) or _BROAD_TILDE_RE.match(norm):
        return True
    return False


def _is_benign_broad_text_search_browser_open(
    comm: str,
    exe: str,
    cmdline: str,
    path: str,
    cat: str,
    *,
    has_outbound_connect: bool = False,
) -> bool:
    """
    Fail-closed exemption for trusted system-path text search binaries (rg/grep/ag)
    incidentally opening binary SQLite browser vaults (Cookies / Login Data / cookies.sqlite)
    during an explicit broad recursive directory walk (e.g. ~/.config, /etc).

    Refuses binary-forcing, NUL-defeating, preprocessor, encoding, or unrestricted flags,
    untrusted/missing exe, empty or near-truncation cmdline (hex_ebpf_sensor cmd_raw[512]),
    browser/vault keywords, relative/non-broad paths, or any outbound connect from the
    search tool itself.

    Residual risk: RIPGREP_CONFIG_PATH env var is not visible in /proc/<pid>/cmdline.
    """
    if cat != "browser" or has_outbound_connect:
        return False

    p_parts = [seg for seg in (path or "").strip().replace("\\", "/").lower().split("/") if seg]
    if not p_parts or p_parts[-1] not in _BINARY_BROWSER_VAULT_FNAMES:
        return False

    c = _norm_comm(comm)
    if c not in TRUSTED_TEXT_SEARCH_COMMS:
        return False

    raw_exe = (exe or "").strip()
    if (
        not raw_exe
        or not raw_exe.startswith("/")
        or "(deleted)" in raw_exe.lower()
        or _is_tmp_or_memfd_exe(raw_exe)
    ):
        return False
    norm_exe = _norm_path(raw_exe)
    if norm_exe not in (f"/usr/bin/{c}", f"/bin/{c}"):
        return False

    cmd = (cmdline or "").strip()
    if not cmd or len(cmd) >= _MAX_TRUSTED_SEARCH_CMDLINE_LEN:
        return False

    cmd_l = cmd.lower()
    if any(marker in cmd_l for marker in _SEARCH_DENY_CMDLINE_MARKERS) or _SEARCH_ZEN_RE.search(cmd_l):
        return False

    raw_tokens = cmd.split()
    if len(raw_tokens) < 3:
        return False

    argv0 = raw_tokens[0].strip("'\"")
    if os.path.basename(argv0).lower() != c:
        return False

    deny_short = _SEARCH_DENY_SHORT_FLAGS[c]
    value_short = _SEARCH_VALUE_SHORT_FLAGS[c]

    # Pass 1: Scan every argument token independently for denied flags.
    # Never stop at '--' or skip flag values here because /proc/<pid>/cmdline NUL->space
    # conversion can make a pattern containing '--' or '-e' appear before a real '-a'.
    # For grep/ag (which use getopt_long and accept abbreviated long options like --tex,
    # --binary-f=text, --null-d), enforce an exact allowlist of safe long flags.
    for raw_tok in raw_tokens[1:]:
        tok = raw_tok.strip("'\"")
        if not tok or tok == "-" or tok == "--":
            continue
        if tok.startswith("--"):
            if "=" in tok:
                flag_name, flag_val = tok.split("=", 1)
                flag_val = flag_val.strip("'\"")
            else:
                flag_name, flag_val = tok, None
            if c == "grep":
                if tok == "--binary-files=without-match":
                    continue
                if flag_val is not None:
                    if flag_name not in _GREP_SAFE_VALUE_LONG_FLAGS:
                        return False
                    if flag_name == "--directories" and flag_val not in ("recurse", "skip"):
                        return False
                    if flag_name == "--devices" and flag_val != "skip":
                        return False
                else:
                    if flag_name not in _GREP_SAFE_BOOL_LONG_FLAGS and flag_name not in _GREP_SAFE_VALUE_LONG_FLAGS:
                        return False
            elif c == "ag":
                if flag_val is not None:
                    if flag_name not in _AG_SAFE_VALUE_LONG_FLAGS:
                        return False
                else:
                    if flag_name not in _AG_SAFE_BOOL_LONG_FLAGS and flag_name not in _AG_SAFE_VALUE_LONG_FLAGS:
                        return False
            else:
                if flag_name in _SEARCH_DENY_LONG_FLAGS:
                    return False
                if flag_name == "--binary-files" and tok != "--binary-files=without-match":
                    return False
        elif tok.startswith("-"):
            for ch in tok[1:]:
                if ch in deny_short:
                    return False
                if ch in value_short:
                    break

    # Pass 2: Parse flags, validate globs & grep recursion, and collect positional args.
    has_explicit_pattern = False
    has_grep_recursive = False
    positionals: list[str] = []
    after_double_dash = False
    i = 1
    while i < len(raw_tokens):
        tok = raw_tokens[i].strip("'\"")
        i += 1
        if not tok:
            return False
        if after_double_dash:
            positionals.append(tok)
            continue
        if tok == "--":
            after_double_dash = True
            continue
        if tok.startswith("--"):
            if "=" in tok:
                flag_name, flag_val = tok.split("=", 1)
                flag_val = flag_val.strip("'\"")
                if flag_name == "--regexp":
                    has_explicit_pattern = True
                elif flag_name in ("--glob", "--iglob"):
                    if not flag_val.startswith("!"):
                        return False
                elif flag_name == "--directories" and flag_val == "recurse":
                    has_grep_recursive = True
            else:
                if tok in ("--recursive", "--dereference-recursive"):
                    has_grep_recursive = True
                elif tok == "--regexp":
                    if i >= len(raw_tokens):
                        return False
                    has_explicit_pattern = True
                    i += 1
                elif tok in ("--glob", "--iglob"):
                    if i >= len(raw_tokens):
                        return False
                    gval = raw_tokens[i].strip("'\"")
                    i += 1
                    if not gval.startswith("!"):
                        return False
                elif tok == "--directories":
                    if i >= len(raw_tokens):
                        return False
                    dval = raw_tokens[i].strip("'\"")
                    i += 1
                    if dval not in ("recurse", "skip"):
                        return False
                    if dval == "recurse":
                        has_grep_recursive = True
                elif tok == "--devices":
                    if i >= len(raw_tokens):
                        return False
                    dev_val = raw_tokens[i].strip("'\"")
                    i += 1
                    if dev_val != "skip":
                        return False
                elif (
                    (c == "grep" and tok in (_GREP_SAFE_VALUE_LONG_FLAGS - {"--color", "--colour"}))
                    or (c == "ag" and tok in _AG_SAFE_VALUE_LONG_FLAGS)
                    or (c == "rg" and tok in _SEARCH_VALUE_LONG_FLAGS)
                ):
                    if i >= len(raw_tokens):
                        return False
                    i += 1
            continue
        if tok.startswith("-") and len(tok) > 1:
            chars = tok[1:]
            j = 0
            while j < len(chars):
                ch = chars[j]
                if c == "grep" and ch in ("r", "R"):
                    has_grep_recursive = True
                if ch in value_short:
                    attached = chars[j + 1 :]
                    if attached:
                        val = attached
                    else:
                        if i >= len(raw_tokens):
                            return False
                        val = raw_tokens[i].strip("'\"")
                        i += 1
                    if ch in _SEARCH_PATTERN_SHORT_FLAGS:
                        has_explicit_pattern = True
                    elif ch in _SEARCH_GLOB_SHORT_FLAGS:
                        if not val.startswith("!"):
                            return False
                    elif c == "grep" and ch == "d":
                        if val not in ("recurse", "skip"):
                            return False
                        if val == "recurse":
                            has_grep_recursive = True
                    elif c == "grep" and ch == "D" and val != "skip":
                        return False
                    break
                j += 1
            continue
        positionals.append(tok)

    if c == "grep" and not has_grep_recursive:
        return False

    if has_explicit_pattern:
        path_args = positionals
    else:
        if len(positionals) < 2:
            return False
        path_args = positionals[1:]

    if not path_args:
        return False
    return all(_is_broad_search_dir(p) for p in path_args)


def _is_exempt_cred_access(
    comm: str,
    exe: str,
    cmdline: str,
    path: str,
    cat: str,
    *,
    is_electron_ancestor: bool = False,
    ancestor_comm: str = "",
    allow_broad_text_search: bool = False,
    has_outbound_connect: bool = False,
    parent_cmdline: str = "",
) -> bool:
    """Return True if this process legitimately owns/accesses this credential path."""
    if not cat:
        return True
    if exe and _is_tmp_or_memfd_exe(exe):
        return False

    c = _norm_comm(comm)
    p_l = (path or "").lower().replace("\\", "/")

    if cat in ("ssh_key", "ssh_auth") and c in TRUSTED_SSH_COMMS:
        return True
    if cat == "gnupg" and c in TRUSTED_GPG_COMMS:
        return True
    if cat == "shadow" and c in TRUSTED_SHADOW_COMMS:
        return True
    if cat == "npmrc" and c in TRUSTED_NPMRC_COMMS:
        return True
    if cat == "browser":
        # Verified installed browser binary (even when eBPF reports a worker thread comm like
        # ThreadPoolForeg / Chrome_ChildIOT); fails closed on empty/untrusted exe, cross-browser
        # profile reads, and CDP remote-debugging targeting non-/tmp profiles.
        if _is_installed_browser_exe(exe):
            if _is_foreign_browser_profile_path(exe, path):
                return False
            if _has_suspicious_browser_remote_debugging(cmdline) or _has_suspicious_browser_remote_debugging(parent_cmdline):
                return False
            return True
        # Electron app (or its own direct Chromium renderer/network utility child) opening its own profile
        is_self_electron = (bool(exe) and _is_electron_comm(c, exe, cmdline)) or (
            is_electron_ancestor and (c == _norm_comm(ancestor_comm) or c in ELECTRON_HELPER_COMMS)
        )
        if is_self_electron:
            p_norm = "/" + p_l.lstrip("/")
            if any(marker in p_norm for marker in _OTHER_BROWSER_PROFILE_MARKERS):
                return False
            return True
        if allow_broad_text_search and _is_benign_broad_text_search_browser_open(
            comm,
            exe,
            cmdline,
            path,
            cat,
            has_outbound_connect=has_outbound_connect,
        ):
            return True
    return False


def _extract_vault_path_from_cmdline(comm: str, cmdline: str) -> tuple[str, str]:
    """Detect explicit vault-file reads in an exec cmdline; returns (matched_marker, category) or ('', '')."""
    c = _norm_comm(comm)
    if c in TRUSTED_SSH_COMMS or c in TRUSTED_GPG_COMMS or c in TRUSTED_SHADOW_COMMS:
        return "", ""
    cmd_l = (cmdline or "").lower()
    if not cmd_l:
        return "", ""
    # Skip harmless code search commands (grep/rg) unless piped/combined with exfil or reading raw keys
    for marker, cat in _VAULT_CMDLINE_PATTERNS:
        idx = cmd_l.find(marker)
        if idx == -1:
            continue
        if cat == "ssh":
            tail = cmd_l[idx : idx + 32].split()[0].strip("'\",;")
            if tail.endswith(".pub"):
                continue
        return marker, cat
    return "", ""


def _has_container_ancestor(ancestors: list[Node]) -> bool:
    return any(_norm_comm(a.comm) in CONTAINER_RUNTIME_COMMS for a in ancestors)


def _is_benign_memfd(comm: str, memfd_name: str, exe: str = "") -> bool:
    """Exempt legitimate Mesa, Wayland, Chromium, PipeWire, PulseAudio, Firefox, Xwayland, bash-heredoc & service memfds."""
    if exe and _is_tmp_or_memfd_exe(exe):
        return False
    c = _norm_comm(comm)
    n = (memfd_name or "").strip().lower()
    if any(bad in n for bad in ("payload", "shellcode", "implant", "dropper", "stage2", "beacon")):
        return False
    if c in BENIGN_MEMFD_COMMS:
        return True
    if n and any(m in n for m in BENIGN_MEMFD_NAME_MARKERS):
        return True
    # Bare generic "anon" memfd used by Chromium/GTK/Wayland/Python-libffi/system services
    if n == "anon" and exe:
        e_norm = _norm_path(exe)
        if e_norm.startswith(("/usr/", "/opt/", "/lib/")):
            return True
        if "/.venv/bin/python" in e_norm.lower() and not _is_tmp_or_memfd_exe(e_norm):
            return True
    return False


def _is_drop_dir_path(path: str) -> bool:
    """Return True for files dropped in ~/Downloads, /tmp, /dev/shm, or /var/tmp."""
    p = _norm_path(path)
    if not p:
        return False
    p_l = p.lower()
    # Skip transient compiler scratch files in /tmp
    fp = Path(p)
    if fp.parent == Path("/tmp"):
        name = fp.name
        if name.endswith(".tmp"):
            return False
        if name.startswith("cc") and name.endswith(_TRANSIENT_CC_SUFFIXES):
            return False
    if p.startswith(("/tmp/", "/dev/shm/", "/var/tmp/")):
        return True
    if "/downloads/" in p_l:
        return True
    home_dl = str(Path.home() / "Downloads") + "/"
    if p.startswith(home_dl):
        return True
    return False


def _exec_matches_dropped_path(comm: str, exe: str, detail: str, dropped_path: str) -> bool:
    """Return True if an exec event executes the dropped file (directly or via script interpreter)."""
    if not dropped_path:
        return False
    dp_norm = _norm_path(dropped_path)
    dp_l = dp_norm.lower()

    # Direct binary/shebang execution
    if exe and _norm_path(exe) == dp_norm:
        return True

    cmd = (detail or "").strip()
    if not cmd:
        return False

    tokens = [tok.strip("'\"();") for tok in cmd.split() if tok.strip("'\"();")]
    if not tokens:
        return False
    if _norm_path(tokens[0]) == dp_norm:
        return True

    # Interpreter executing a script (never match non-executable archives/docs like .tar.gz)
    if dp_l.endswith(NON_EXECUTABLE_DROP_EXTS):
        return False
    c = _norm_comm(comm)
    if c in SCRIPT_INTERPRETER_COMMS:
        for tok in tokens[1:]:
            if _norm_path(tok) == dp_norm:
                return True
        if re.search(r"(?:^|[\s'\"(;])" + re.escape(dp_norm) + r"(?:$|[\s'\"();&|])", cmd):
            return True
    return False


def _extract_ptrace_target(detail: str, meta: dict[str, Any]) -> str:
    t = str(meta.get("target_comm") or meta.get("child_comm") or meta.get("target") or "").strip()
    if t:
        return t
    d = (detail or "").strip()
    if not d:
        return ""
    if "->" in d:
        d = d.rsplit("->", 1)[1].strip()
    tokens = d.split()
    for tok in reversed(tokens):
        if not tok.startswith("pid=") and not tok.isdigit():
            return tok.strip("()[]'\",:")
    return d


def _is_real_memfd_exec(ev: RecordedEvent, node_exe: str = "") -> bool:
    """Return True iff exec actually executed a memfd binary (never match 'memfd:' inside CLI prompt args)."""
    if ev.meta.get("is_memfd"):
        return True
    exe_l = str(ev.meta.get("exe", node_exe) or "").strip().lower()
    if "memfd:" in exe_l:
        return True
    det_l = (ev.detail or "").strip().lower()
    if not exe_l and det_l:
        first_tok = det_l.split()[0].strip("'\"")
        if first_tok.startswith(("memfd:", "/memfd:")):
            return True
    return False


def _is_suspicious_exec_after_memfd(ev: RecordedEvent) -> bool:
    if _is_real_memfd_exec(ev):
        return True
    det_l = (ev.detail or "").lower()
    c = _norm_comm(ev.comm)
    if ("/proc/self/fd/" in det_l or re.search(r"/proc/\d+/fd/\d+", det_l)) and c not in SELF_FD_REEXEC_COMMS:
        return True
    if ev.meta.get("is_deleted") or ev.meta.get("is_tmp_exec"):
        return True
    if ev.score >= 0.45 or ev.ae_ratio >= 2.6:
        return True
    if c in SHELL_COMMS and (
        "/dev/tcp/" in det_l or "curl " in det_l or "wget " in det_l or "base64" in det_l
        or bool(re.search(r"(?<![a-z0-9_.-])\b(?:ba|da|z)?sh\s+-[a-z]*i\b", det_l))
    ):
        return True
    return False


def _fmt_ev(ev: RecordedEvent) -> str:
    det = (ev.detail or "").strip()
    if len(det) > 80:
        det = det[:77] + "..."
    return f"{ev.kind}:{ev.comm or ev.pid}({det})" if det else f"{ev.kind}:{ev.comm or ev.pid}"


# ---------------------------------------------------------------------------
# KillChainCorrelator
# ---------------------------------------------------------------------------

class KillChainCorrelator:
    """
    Sliding-window, process-tree-aware multi-step kill-chain correlation engine.

    Tracks bounded process trees in memory (auto-pruning entries older than 10 minutes
    and capping node count cleanly for multi-week daemon uptime) and evaluates 7 high-precision
    kill-chain rules with per-(root_pid, rule) deduplication.
    """

    def __init__(
        self,
        window_s: float = 60.0,
        max_node_age_s: float = 600.0,
        max_nodes: int = 8192,
        clock: Callable[[], float] | None = None,
    ):
        self.window_s = float(window_s)
        self.max_node_age_s = float(max_node_age_s)
        self.max_nodes = int(max_nodes)
        self._clock: Callable[[], float] = clock or time.time

        self._nodes: dict[int, Node] = {}
        self._children: dict[int, set[int]] = {}
        self._fired: dict[tuple[int, str], float] = {}
        self._recent_file_events: dict[str, _FileDrop] = {}
        self._recent_clips: deque[RecordedEvent] = deque(maxlen=32)
        self._recent_dns: deque[RecordedEvent] = deque(maxlen=128)
        # Tracks PIDs that executed a recently dropped file -> _FileDrop
        self._dropped_execs: dict[int, _FileDrop] = {}

        self._chains_triggered: int = 0
        self._last_prune_ts: float = 0.0

    # ------------------------------------------------------------------
    # Graph Maintenance & Bounded Pruning
    # ------------------------------------------------------------------

    def _unlink_child(self, ppid: int, pid: int) -> None:
        if ppid <= 0:
            return
        ch = self._children.get(ppid)
        if ch is not None:
            ch.discard(pid)
            if not ch:
                self._children.pop(ppid, None)

    def _link_child(self, ppid: int, pid: int) -> None:
        if ppid <= 0 or pid <= 0 or ppid == pid:
            return
        self._children.setdefault(ppid, set()).add(pid)

    def _upsert_node(
        self,
        pid: int,
        ppid: int,
        comm: str,
        exe: str,
        cmdline: str,
        now: float,
        *,
        is_exec: bool = False,
        pcomm: str = "",
    ) -> Node:
        # Ensure parent stub exists when pcomm is supplied and parent not yet recorded
        if ppid > 1 and ppid != pid and ppid not in self._nodes and pcomm:
            p_node = Node(
                pid=ppid,
                ppid=0,
                comm=pcomm,
                exe="",
                first_ts=now,
                last_ts=now,
                exec_comm=pcomm,
            )
            self._nodes[ppid] = p_node

        node = self._nodes.get(pid)
        if node is None:
            node = Node(
                pid=pid,
                ppid=ppid if ppid != pid else 0,
                comm=comm,
                exe=exe,
                first_ts=now,
                last_ts=now,
                cmdline=cmdline,
                exec_comm=comm if is_exec else "",
            )
            self._nodes[pid] = node
            self._link_child(node.ppid, pid)
        else:
            # Handle PID reuse cleanly: if exec arrives with a different non-zero ppid,
            # reset the node so stale events from a dead PID never leak across trees.
            if is_exec and ppid > 0 and node.ppid > 0 and ppid != node.ppid:
                self._unlink_child(node.ppid, pid)
                node.ppid = ppid
                node.comm = comm or node.comm
                node.exec_comm = comm
                node.exe = exe
                node.cmdline = cmdline
                node.first_ts = now
                node.last_ts = now
                node.events_deque.clear()
                self._dropped_execs.pop(pid, None)
                self._link_child(ppid, pid)
            else:
                if ppid > 0 and ppid != pid and node.ppid == 0:
                    node.ppid = ppid
                    self._link_child(ppid, pid)
                if comm:
                    # Only exec events (or populating an empty comm) may update node.comm / exec_comm.
                    # Prevents internal worker thread names (ThreadPoolForeg, Chrome_ChildIOT,
                    # tokio-runtime-w, DOM Worker) or post-exec prctl(PR_SET_NAME) spoofing on
                    # cred_open/connect events from overwriting the process leader's comm.
                    if is_exec:
                        node.comm = comm
                        node.exec_comm = comm
                    elif not node.comm:
                        node.comm = comm
                if exe:
                    node.exe = exe
                if cmdline:
                    node.cmdline = cmdline
                if now > node.last_ts:
                    node.last_ts = now

        # Keep active ancestor chain fresh so live long-running roots don't get prematurely pruned
        cur = node.ppid
        visited = {pid}
        steps = 0
        while cur > 1 and cur not in visited and steps < 16:
            visited.add(cur)
            parent = self._nodes.get(cur)
            if parent is None:
                break
            if now > parent.last_ts:
                parent.last_ts = now
            cur = parent.ppid
            steps += 1

        return node

    def prune(self, now: float | None = None, protect_pid: int = 0) -> int:
        """Prune entries older than max_node_age_s (default 10 min) and enforce max_nodes cap."""
        t = self._clock() if now is None else float(now)
        self._last_prune_ts = t
        removed = 0

        # 1. Age-based node pruning
        cutoff = t - self.max_node_age_s
        stale_pids = [pid for pid, n in self._nodes.items() if n.last_ts < cutoff and pid != protect_pid]
        for pid in stale_pids:
            node = self._nodes.pop(pid, None)
            if node is not None:
                self._unlink_child(node.ppid, pid)
                self._children.pop(pid, None)
                self._dropped_execs.pop(pid, None)
                removed += 1

        # 2. Hard table-size cap (LRU eviction by last_ts)
        if len(self._nodes) > self.max_nodes:
            target_sz = max(1, int(self.max_nodes * 0.85))
            overflow = len(self._nodes) - target_sz
            oldest = sorted(
                ((pid, n) for pid, n in self._nodes.items() if pid != protect_pid),
                key=lambda kv: kv[1].last_ts,
            )[:overflow]
            for pid, node in oldest:
                self._nodes.pop(pid, None)
                self._unlink_child(node.ppid, pid)
                self._children.pop(pid, None)
                self._dropped_execs.pop(pid, None)
                removed += 1

        # 3. Bound auxiliary caches
        aux_cutoff = t - max(self.window_s * 2.0, self.max_node_age_s)
        for k in [k for k, ts in self._fired.items() if ts < aux_cutoff]:
            self._fired.pop(k, None)
        if len(self._fired) > 4096:
            for k, _ in sorted(self._fired.items(), key=lambda kv: kv[1])[: len(self._fired) - 2048]:
                self._fired.pop(k, None)

        file_cutoff = t - max(self.window_s * 2.0, self.max_node_age_s)
        for p in [p for p, fd in self._recent_file_events.items() if fd.ts < file_cutoff]:
            self._recent_file_events.pop(p, None)
        if len(self._recent_file_events) > 2048:
            for p, _ in sorted(
                self._recent_file_events.items(), key=lambda kv: kv[1].ts
            )[: len(self._recent_file_events) - 1024]:
                self._recent_file_events.pop(p, None)

        for pid in [p for p, fd in self._dropped_execs.items() if fd.ts < file_cutoff or p not in self._nodes]:
            self._dropped_execs.pop(pid, None)

        return removed

    def _maybe_prune(self, now: float) -> None:
        if (
            len(self._nodes) > self.max_nodes
            or (self._last_prune_ts > 0.0 and (now - self._last_prune_ts) >= 30.0)
        ):
            self.prune(now)
        elif self._last_prune_ts == 0.0:
            self._last_prune_ts = now

    # ------------------------------------------------------------------
    # Lineage & Tree Queries
    # ------------------------------------------------------------------

    def _ancestor_nodes(self, pid: int, max_depth: int = 16, stop_at_boundary: bool = False) -> list[Node]:
        """Return oldest-to-newest list of Nodes ending at `pid`."""
        chain: list[Node] = []
        visited: set[int] = set()
        cur = pid
        while cur > 0 and cur not in visited and len(chain) < max_depth:
            if stop_at_boundary and chain and cur <= 1:
                break
            node = self._nodes.get(cur)
            if node is None:
                break
            if stop_at_boundary and chain and _norm_comm(node.comm) in TREE_BOUNDARY_COMMS:
                break
            chain.append(node)
            visited.add(cur)
            if stop_at_boundary and (_norm_comm(node.comm) in TREE_BOUNDARY_COMMS or cur <= 1):
                break
            cur = node.ppid
        chain.reverse()
        return chain

    def get_lineage(self, pid: int, max_depth: int = 8) -> list[str]:
        """Return process-name lineage from oldest ancestor down to `pid`, e.g. ['npm','node','bash','curl']."""
        if pid <= 0 or max_depth <= 0:
            return []
        nodes = self._ancestor_nodes(pid, max_depth=max_depth, stop_at_boundary=False)
        return [n.comm or str(n.pid) for n in nodes]

    def _lineage_from_anchor(self, anchor_pid: int, pid: int, max_depth: int = 8) -> list[str]:
        nodes = self._ancestor_nodes(pid, max_depth=max(max_depth, 16), stop_at_boundary=False)
        for i, n in enumerate(nodes):
            if n.pid == anchor_pid:
                sliced = nodes[i:]
                if len(sliced) > max_depth:
                    sliced = sliced[-max_depth:]
                return [x.comm or str(x.pid) for x in sliced]
        return self.get_lineage(pid, max_depth=max_depth)

    def _tree_root_node(self, pid: int) -> Node | None:
        anc = self._ancestor_nodes(pid, max_depth=16, stop_at_boundary=True)
        return anc[0] if anc else self._nodes.get(pid)

    def _subtree_nodes(self, root_pid: int, max_visit: int = 512) -> list[Node]:
        """BFS over a process subtree rooted at `root_pid`, stopping at session/service boundaries."""
        root = self._nodes.get(root_pid)
        if root is None:
            return []
        # Never walk children of init/systemd/Hyprland/terminals — sibling services must stay isolated!
        if root_pid <= 1 or _norm_comm(root.comm) in TREE_BOUNDARY_COMMS:
            return [root]
        out: list[Node] = []
        q: deque[int] = deque([root_pid])
        visited: set[int] = {root_pid}
        while q and len(out) < max_visit:
            cur = q.popleft()
            n = self._nodes.get(cur)
            if n is not None:
                out.append(n)
            for cpid in self._children.get(cur, ()):
                if cpid not in visited and cpid in self._nodes:
                    child = self._nodes[cpid]
                    if _norm_comm(child.comm) in TREE_BOUNDARY_COMMS:
                        continue
                    visited.add(cpid)
                    q.append(cpid)
        return out

    def _recent_tree_events(self, root_pid: int, now: float) -> list[tuple[Node, RecordedEvent]]:
        """Collect all events in subtree rooted at `root_pid` within `self.window_s` of `now`."""
        cutoff = now - self.window_s
        out: list[tuple[Node, RecordedEvent]] = []
        for n in self._subtree_nodes(root_pid):
            for ev in n.events_deque:
                if cutoff <= ev.ts <= now + 5.0:
                    out.append((n, ev))
        out.sort(key=lambda pair: pair[1].ts)
        return out

    def _emit_once(
        self,
        alerts: list[ChainAlert],
        now: float,
        *,
        rule: str,
        severity: str,
        score: float,
        root_pid: int,
        pid: int,
        comm: str,
        evidence: str,
        events: list[str],
    ) -> None:
        key = (root_pid, rule)
        last = self._fired.get(key)
        if last is not None and (now - last) < self.window_s:
            return
        self._fired[key] = now
        self._chains_triggered += 1
        lineage = self._lineage_from_anchor(root_pid, pid)
        lineage_str = " -> ".join(lineage) if lineage else (comm or str(pid))
        full_evidence = f"lineage=[{lineage_str}] | {evidence}"
        alerts.append(
            ChainAlert(
                rule=rule,
                severity=severity,
                score=round(float(score), 4),
                root_pid=root_pid,
                pid=pid,
                subject=f"{rule}: pid={pid} {comm or 'unknown'}",
                lineage=lineage,
                evidence=full_evidence,
                events=events[:12],
            )
        )

    def stats(self) -> dict[str, int]:
        """Return bounded-graph telemetry: {'active_trees': int, 'chains_triggered': int}."""
        roots: set[int] = set()
        for pid, node in self._nodes.items():
            if _norm_comm(node.comm) in TREE_BOUNDARY_COMMS:
                continue
            r = self._tree_root_node(pid)
            if r is not None:
                roots.add(r.pid)
        return {
            "active_trees": len(roots),
            "chains_triggered": self._chains_triggered,
        }

    # ------------------------------------------------------------------
    # Event Ingestion & 7 Multi-Step Kill-Chain Rules
    # ------------------------------------------------------------------

    def record_event(
        self,
        kind: str,
        pid: int,
        ppid: int = 0,
        comm: str = "",
        detail: str = "",
        score: float = 0.0,
        ae_ratio: float = 0.0,
        meta: dict | None = None,
    ) -> list[ChainAlert]:
        """
        Ingest a telemetry event, update the bounded process-tree graph, and evaluate
        all 7 multi-step kill-chain rules within `window_s`.
        """
        m: dict[str, Any] = dict(meta) if meta else {}
        ts_val = m.get("ts")
        now = float(ts_val) if isinstance(ts_val, (int, float)) and ts_val > 0 else self._clock()
        self._maybe_prune(now)

        k = (kind or "").strip().lower()
        if k in ("dns_raw", "dns_resolved"):
            k = "dns"

        # Normalize event-specific detail payloads
        if k == "cred_open" and not detail and m.get("path"):
            detail = str(m["path"])
        elif k == "persist_write" and not detail and m.get("path"):
            detail = str(m["path"])
        elif k == "file_event" and not detail and m.get("path"):
            detail = str(m["path"])
        elif k == "kmod" and not detail and (m.get("module") or m.get("kmod")):
            detail = str(m.get("module") or m.get("kmod"))
        elif k == "memfd" and not detail and (m.get("name") or m.get("memfd_name")):
            detail = str(m.get("name") or m.get("memfd_name"))
        elif k == "ptrace" and not detail and m.get("target_comm"):
            detail = str(m["target_comm"])
        elif k == "connect" and not detail and (m.get("dst_ip") or m.get("remote_ip") or m.get("domain")):
            host, port = _extract_connect_target("", m)
            detail = f"{host}:{port}" if port else host

        # Global file-drop tracking (works even when inotify emits pid=0)
        if k == "file_event":
            fpath = _norm_path(str(m.get("path") or detail))
            if fpath and _is_drop_dir_path(fpath):
                self._recent_file_events[fpath] = _FileDrop(
                    ts=now,
                    path=fpath,
                    pid=pid,
                    mask=str(m.get("mask", "")),
                    score=float(score),
                )

        ev = RecordedEvent(
            ts=now,
            kind=k,
            pid=pid,
            comm=comm,
            detail=detail,
            score=float(score),
            ae_ratio=float(ae_ratio),
            meta=m,
        )

        # Handle pid <= 0 events (inotify file_event, resolved DNS, wl-paste clip) without creating fake PID 0 node
        if pid <= 0:
            if k == "clip":
                self._recent_clips.append(ev)
            elif k == "dns":
                self._recent_dns.append(ev)
            return []

        exe = str(m.get("exe", ""))
        cmdline = str(m.get("cmdline", ""))
        if k == "exec":
            if not cmdline and detail:
                cmdline = detail
            if not exe and detail:
                first_tok = detail.strip().split()[0] if detail.strip() else ""
                if first_tok.startswith("/") or "memfd:" in first_tok:
                    exe = first_tok
        pcomm = str(m.get("pcomm") or m.get("parent_comm") or "")

        node = self._upsert_node(
            pid=pid,
            ppid=ppid,
            comm=comm,
            exe=exe,
            cmdline=cmdline,
            now=now,
            is_exec=(k == "exec"),
            pcomm=pcomm,
        )
        # Keep event comm synchronized with known node comm
        if not ev.comm and node.comm:
            ev.comm = node.comm
        node.events_deque.append(ev)

        if len(self._nodes) > self.max_nodes:
            self.prune(now, protect_pid=pid)

        # Link exec of a recently dropped file in ~/Downloads, /tmp, or /dev/shm
        if k == "exec" and self._recent_file_events:
            cutoff = now - self.window_s
            for fpath, drop in list(self._recent_file_events.items()):
                if drop.ts < cutoff:
                    continue
                if _exec_matches_dropped_path(node.comm, node.exe, detail or cmdline, fpath):
                    self._dropped_execs[node.pid] = drop
                    break

        return self._evaluate_rules(node, ev, now)

    def _evaluate_rules(self, node: Node, cur_ev: RecordedEvent, now: float) -> list[ChainAlert]:
        alerts: list[ChainAlert] = []
        ancestors = self._ancestor_nodes(node.pid, max_depth=16, stop_at_boundary=True)
        if not ancestors:
            ancestors = [node]
        tree_root = ancestors[0]
        tree_events = self._recent_tree_events(tree_root.pid, now)

        self._check_supply_chain_vault_theft(alerts, node, ancestors, tree_events, now)
        self._check_agent_vault_guard(alerts, node, cur_ev, ancestors, tree_events, now)
        self._check_cred_theft_and_exfil(alerts, node, tree_root, tree_events, now)
        self._check_browser_to_shell_chain(alerts, node, ancestors, now)
        self._check_fileless_memfd_exec_or_c2(alerts, node, tree_root, tree_events, now)
        self._check_ptrace_credential_injection(alerts, node, cur_ev, tree_root, now)
        self._check_download_exec_persist_and_kmod(alerts, node, cur_ev, tree_root, tree_events, now)
        return alerts

    # ------------------------------------------------------------------
    # Rule 1: supply_chain_vault_theft (alert, 0.96 / 0.98 w/ external connect)
    # ------------------------------------------------------------------

    def _check_supply_chain_vault_theft(
        self,
        alerts: list[ChainAlert],
        node: Node,
        ancestors: list[Node],
        tree_events: list[tuple[Node, RecordedEvent]],
        now: float,
    ) -> None:
        pkg_anc = next((a for a in ancestors if _is_pkg_manager(a.comm)), None)
        if pkg_anc is None:
            return

        pkg_events = self._recent_tree_events(pkg_anc.pid, now)
        vault_ev: tuple[Node, RecordedEvent, str] | None = None
        ext_conn: tuple[Node, RecordedEvent] | None = None

        for n, ev in pkg_events:
            if ev.kind == "connect" and _is_public_connect(ev.detail, ev.meta):
                ext_conn = (n, ev)
            elif ev.kind == "cred_open":
                path = str(ev.meta.get("path") or ev.detail)
                cat = _classify_cred_path(path)
                if not cat:
                    continue
                # Allow package manager itself to read .npmrc; allow trusted ssh/gpg tools
                if cat == "npmrc" and n.pid == pkg_anc.pid:
                    continue
                if _is_exempt_cred_access(n.comm, n.exe, n.cmdline, path, cat):
                    continue
                vault_ev = (n, ev, path)
            elif ev.kind == "exec" and n.pid != pkg_anc.pid:
                marker, cat = _extract_vault_path_from_cmdline(n.comm, ev.detail or n.cmdline)
                if marker and cat:
                    vault_ev = (n, ev, marker)

        if vault_ev is None:
            return

        v_node, v_ev, v_path = vault_ev
        ev_list = [f"pkg_ancestor:{pkg_anc.comm}(pid={pkg_anc.pid})", _fmt_ev(v_ev)]
        score = 0.96
        evidence = f"package manager '{pkg_anc.comm}' descendant '{v_node.comm}' accessed vault '{v_path}'"
        if ext_conn is not None:
            score = 0.98
            ev_list.append(_fmt_ev(ext_conn[1]))
            host, port = _extract_connect_target(ext_conn[1].detail, ext_conn[1].meta)
            evidence += f" + external connect to {host}:{port}"

        self._emit_once(
            alerts,
            now,
            rule="supply_chain_vault_theft",
            severity="alert",
            score=score,
            root_pid=pkg_anc.pid,
            pid=v_node.pid,
            comm=v_node.comm,
            evidence=evidence,
            events=ev_list,
        )

    def _is_direct_electron_child(self, node: Node, electron_anc: Node | None) -> bool:
        """Return True iff `node` is a direct child of an Electron app with matching exe (when set)."""
        if electron_anc is None or node.pid == electron_anc.pid:
            return False
        if node.ppid != electron_anc.pid:
            return False
        if node.exe and _is_tmp_or_memfd_exe(node.exe):
            return False
        if electron_anc.exe and node.exe and _norm_path(node.exe) != _norm_path(electron_anc.exe):
            return False
        return True

    def _is_browser_or_electron_helper_of_ancestor(
        self,
        x_node: Node,
        c_strict_anc_pids: set[int],
    ) -> bool:
        """
        Return True iff `x_node` is a genuine browser or Electron helper process
        belonging to a strict ancestor of `c_node`:
          - Direct Electron network helper child (e.g. NetworkService or
            `--utility-sub-type=network.mojom.NetworkService`) with matching exe.
          - Installed browser child/utility/zygote process (e.g. Chrome_ChildIOT)
            descending from a verified installed browser ancestor in `c_strict_anc_pids`
            without any shell/script-interpreter in between; supports zygote-forked
            connect-only nodes whose `exe` is temporarily empty before `/proc` sync.
        Prevents spoofed child/sibling processes under a shell/interpreter from evading Rule 3.
        """
        if x_node.exe and _is_tmp_or_memfd_exe(x_node.exe):
            return False

        # 1. Direct Electron main-process network helper check
        parent = self._nodes.get(x_node.ppid)
        if (
            parent is not None
            and parent.pid in c_strict_anc_pids
            and bool(parent.exe)
            and _is_electron_comm(parent.comm, parent.exe, parent.cmdline)
        ):
            if not (parent.exe and x_node.exe and _norm_path(x_node.exe) != _norm_path(parent.exe)):
                x_comm_l = _norm_comm(x_node.comm)
                if x_comm_l in ELECTRON_HELPER_COMMS:
                    return True
                if (
                    x_comm_l == _norm_comm(parent.comm)
                    and "--utility-sub-type=network.mojom.NetworkService" in (x_node.cmdline or "")
                ):
                    return True

        # 2. Installed browser multi-process helper (including zygote-forked children with empty exe)
        x_has_browser_exe = bool(x_node.exe and _is_installed_browser_exe(x_node.exe))
        if x_node.exe and not x_has_browser_exe:
            return False
        if not x_node.exe and _norm_comm(x_node.comm) not in (BROWSER_COMMS | ELECTRON_HELPER_COMMS):
            return False

        cur_pid = x_node.ppid
        visited: set[int] = {x_node.pid}
        steps = 0
        while cur_pid > 1 and cur_pid not in visited and steps < 8:
            visited.add(cur_pid)
            anc = self._nodes.get(cur_pid)
            if anc is None:
                break
            anc_comm_l = _norm_comm(anc.comm)
            if anc_comm_l in TREE_BOUNDARY_COMMS or anc_comm_l in SCRIPT_INTERPRETER_COMMS:
                break
            if _is_installed_browser_exe(anc.exe):
                if x_has_browser_exe and _norm_path(x_node.exe) != _norm_path(anc.exe):
                    return False
                if anc.pid in c_strict_anc_pids:
                    return True
            elif anc.exe:
                # Non-browser intermediate binary -> do not walk past it
                break
            elif anc_comm_l not in (BROWSER_COMMS | ELECTRON_HELPER_COMMS):
                break
            cur_pid = anc.ppid
            steps += 1
        return False

    def _is_conn_eligible_for_cred(
        self,
        c_node: Node,
        x_node: Node,
    ) -> bool:
        """
        Return True iff a public connect by `x_node` may be correlated as exfiltration
        for a non-exempt credential read by `c_node`.

        Prevents attributing a strict ancestor AI agent's (or verified browser's, or
        direct Electron/browser ancestor's helper's) normal API sockets to a descendant
        process's cred_open, while preserving detection when:
          - any non-agent descendant/sibling connects out (including spoofed child/sibling
            binaries named after an agent, browser, or NetworkService),
          - the AI agent or browser itself directly opens a non-exempt vault, or
          - the connecting process runs from /tmp or memfd.
        """
        c_strict_anc_pids = {
            a.pid
            for a in self._ancestor_nodes(c_node.pid, max_depth=16, stop_at_boundary=True)
            if a.pid != c_node.pid
        }
        if _is_browser_comm(x_node.comm, x_node.exe) and x_node.pid in c_strict_anc_pids:
            return _is_browser_comm(c_node.comm, c_node.exe)
        if _is_trusted_ai_agent_node(x_node) and x_node.pid in c_strict_anc_pids:
            return _is_ai_agent(c_node)
        if self._is_browser_or_electron_helper_of_ancestor(x_node, c_strict_anc_pids):
            return (
                _is_ai_agent(c_node)
                or _is_electron_comm(c_node.comm, c_node.exe, c_node.cmdline)
                or _is_browser_comm(c_node.comm, c_node.exe)
            )
        return True

    # ------------------------------------------------------------------
    # Rule 2: agent_vault_guard (alert/warn, 0.88)
    # ------------------------------------------------------------------

    def _check_agent_vault_guard(
        self,
        alerts: list[ChainAlert],
        node: Node,
        cur_ev: RecordedEvent,
        ancestors: list[Node],
        tree_events: list[tuple[Node, RecordedEvent]],
        now: float,
    ) -> None:
        if cur_ev.kind != "cred_open":
            return
        agent_anc = next((a for a in ancestors if _is_ai_agent(a)), None)
        if agent_anc is None:
            return

        path = str(cur_ev.meta.get("path") or cur_ev.detail)
        cat = _classify_cred_path(path)
        if not _is_vault_cred_category(cat):
            return
        # Container runtimes (podman/buildah/crun) unpacking OCI rootfs etc/shadow are not host vault theft
        if cat == "shadow" and _has_container_ancestor(ancestors) and not _is_tmp_or_memfd_exe(node.exe):
            return

        is_electron_agent = bool(agent_anc.exe) and _is_electron_comm(agent_anc.comm, agent_anc.exe, agent_anc.cmdline)
        is_direct_electron_helper = is_electron_agent and self._is_direct_electron_child(node, agent_anc)
        parent_node = self._nodes.get(node.ppid)
        if _is_exempt_cred_access(
            node.comm,
            node.exe,
            node.cmdline,
            path,
            cat,
            is_electron_ancestor=is_direct_electron_helper,
            ancestor_comm=agent_anc.comm,
            allow_broad_text_search=True,
            has_outbound_connect=_node_has_outbound_connect(node),
            parent_cmdline=parent_node.cmdline if parent_node is not None else "",
        ):
            return

        # Cloud CLIs (e.g. aws CLI) reading .aws/credentials under an agent -> softer warn
        c = _norm_comm(node.comm)
        if cat == "aws" and c in TRUSTED_CLOUD_CLI_COMMS:
            severity = "warn"
            score = 0.72
        else:
            severity = "alert"
            score = 0.88

        agent_events = self._recent_tree_events(agent_anc.pid, now)
        ext_conn = next(
            (
                ev
                for n, ev in agent_events
                if ev.kind == "connect"
                and _is_public_connect(ev.detail, ev.meta)
                and self._is_conn_eligible_for_cred(node, n)
            ),
            None,
        )
        ev_list = [f"agent_ancestor:{agent_anc.comm}(pid={agent_anc.pid})", _fmt_ev(cur_ev)]
        evidence = f"AI agent/MCP '{agent_anc.comm}' tree process '{node.comm}' opened vault '{path}'"
        if ext_conn is not None and severity == "alert":
            score = 0.94
            ev_list.append(_fmt_ev(ext_conn))
            host, port = _extract_connect_target(ext_conn.detail, ext_conn.meta)
            evidence += f" + public connect {host}:{port}"

        self._emit_once(
            alerts,
            now,
            rule="agent_vault_guard",
            severity=severity,
            score=score,
            root_pid=agent_anc.pid,
            pid=node.pid,
            comm=node.comm,
            evidence=evidence,
            events=ev_list,
        )

    # ------------------------------------------------------------------
    # Rule 3: cred_theft_and_exfil (alert, 0.95)
    # ------------------------------------------------------------------

    def _check_cred_theft_and_exfil(
        self,
        alerts: list[ChainAlert],
        node: Node,
        tree_root: Node,
        tree_events: list[tuple[Node, RecordedEvent]],
        now: float,
    ) -> None:
        is_electron_root = bool(tree_root.exe) and _is_electron_comm(tree_root.comm, tree_root.exe, tree_root.cmdline)
        cred_hits: list[tuple[Node, RecordedEvent, str]] = []
        pub_conns: list[tuple[Node, RecordedEvent]] = []

        for n, ev in tree_events:
            if ev.kind == "cred_open":
                path = str(ev.meta.get("path") or ev.detail)
                cat = _classify_cred_path(path)
                if not cat:
                    continue
                if cat == "shadow" and not _is_tmp_or_memfd_exe(n.exe):
                    n_anc = self._ancestor_nodes(n.pid, max_depth=16, stop_at_boundary=True)
                    if _has_container_ancestor(n_anc):
                        continue
                n_parent = self._nodes.get(n.ppid)
                is_direct_electron_helper = is_electron_root and self._is_direct_electron_child(n, tree_root)
                if _is_exempt_cred_access(
                    n.comm,
                    n.exe,
                    n.cmdline,
                    path,
                    cat,
                    is_electron_ancestor=is_direct_electron_helper,
                    ancestor_comm=tree_root.comm,
                    allow_broad_text_search=True,
                    has_outbound_connect=_node_has_outbound_connect(n),
                    parent_cmdline=n_parent.cmdline if n_parent is not None else "",
                ):
                    continue
                cred_hits.append((n, ev, path))
            elif ev.kind == "connect" and _is_public_connect(ev.detail, ev.meta):
                pub_conns.append((n, ev))

        if not cred_hits or not pub_conns:
            return

        # Match the most recent non-exempt cred_open with the most recent eligible public connect.
        matched_cred: tuple[Node, RecordedEvent, str] | None = None
        matched_conn: tuple[Node, RecordedEvent] | None = None
        for c_node, c_ev, c_path in reversed(cred_hits):
            for x_node, x_ev in reversed(pub_conns):
                if self._is_conn_eligible_for_cred(c_node, x_node):
                    matched_cred = (c_node, c_ev, c_path)
                    matched_conn = (x_node, x_ev)
                    break
            if matched_cred is not None:
                break

        if matched_cred is None or matched_conn is None:
            return
        c_node, c_ev, c_path = matched_cred
        x_node, x_ev = matched_conn
        host, port = _extract_connect_target(x_ev.detail, x_ev.meta)
        trigger_node = x_node if x_ev.ts >= c_ev.ts else c_node

        self._emit_once(
            alerts,
            now,
            rule="cred_theft_and_exfil",
            severity="alert",
            score=0.95,
            root_pid=tree_root.pid,
            pid=trigger_node.pid,
            comm=trigger_node.comm,
            evidence=(
                f"vault read '{c_path}' by '{c_node.comm}' + public outbound connect "
                f"{host}:{port} by '{x_node.comm}'"
            ),
            events=[_fmt_ev(c_ev), _fmt_ev(x_ev)],
        )

    # ------------------------------------------------------------------
    # Rule 4: browser_to_shell_chain (alert, 0.92)
    # ------------------------------------------------------------------

    def _check_browser_to_shell_chain(
        self,
        alerts: list[ChainAlert],
        node: Node,
        ancestors: list[Node],
        now: float,
    ) -> None:
        browser_idx = next(
            (
                i
                for i, a in enumerate(ancestors)
                if _is_installed_browser_exe(a.exe)
                or (_norm_comm(a.comm) in BROWSER_COMMS and not _is_tmp_or_memfd_exe(a.exe))
            ),
            None,
        )
        if browser_idx is None:
            return

        shell_node = next(
            (a for a in ancestors[browser_idx + 1 :] if _norm_comm(a.comm) in SHELL_COMMS),
            None,
        )
        if shell_node is None:
            return

        browser_anc = ancestors[browser_idx]
        # Only inspect events inside the SHELL subtree (never the browser's own normal connect/memfd!)
        shell_events = self._recent_tree_events(shell_node.pid, now)
        action_hit: tuple[Node, RecordedEvent] | None = None
        for n, ev in shell_events:
            if ev.kind == "connect" and _is_outbound_connect(ev.detail, ev.meta):
                action_hit = (n, ev)
                break
            if ev.kind == "memfd" and not _is_benign_memfd(n.comm, str(ev.meta.get("name") or ev.detail), n.exe):
                action_hit = (n, ev)
                break
            if ev.kind == "persist_write":
                action_hit = (n, ev)
                break
            if ev.kind == "cred_open":
                path = str(ev.meta.get("path") or ev.detail)
                cat = _classify_cred_path(path)
                if cat and not _is_exempt_cred_access(n.comm, n.exe, n.cmdline, path, cat):
                    action_hit = (n, ev)
                    break

        if action_hit is None:
            return

        a_node, a_ev = action_hit
        self._emit_once(
            alerts,
            now,
            rule="browser_to_shell_chain",
            severity="alert",
            score=0.92,
            root_pid=browser_anc.pid,
            pid=a_node.pid,
            comm=a_node.comm,
            evidence=(
                f"browser '{browser_anc.comm}' spawned shell '{shell_node.comm}' "
                f"followed by {a_ev.kind} ({a_ev.detail or a_node.comm})"
            ),
            events=[
                f"browser:{browser_anc.comm}(pid={browser_anc.pid})",
                f"shell:{shell_node.comm}(pid={shell_node.pid})",
                _fmt_ev(a_ev),
            ],
        )

    # ------------------------------------------------------------------
    # Rule 5: fileless_memfd_exec_or_c2 (alert, 0.94)
    # ------------------------------------------------------------------

    def _check_fileless_memfd_exec_or_c2(
        self,
        alerts: list[ChainAlert],
        node: Node,
        tree_root: Node,
        tree_events: list[tuple[Node, RecordedEvent]],
        now: float,
    ) -> None:
        memfd_hit: tuple[Node, RecordedEvent] | None = None
        memfd_exec_hit: tuple[Node, RecordedEvent] | None = None
        follow_hit: tuple[Node, RecordedEvent] | None = None

        for n, ev in tree_events:
            if ev.kind == "memfd":
                mname = str(ev.meta.get("name") or ev.detail)
                if not _is_benign_memfd(n.comm, mname, n.exe):
                    # Fast-exit /proc/self/exe child (comm=="exe", exe already gone) creating bare "anon" memfd
                    # under a trusted installed browser, Electron app, or AI agent supervisor (not memfd: exec!)
                    if (
                        (mname or "").strip().lower() == "anon"
                        and _norm_comm(n.comm) == "exe"
                        and not n.exe
                    ):
                        n_anc = self._ancestor_nodes(n.pid, max_depth=8, stop_at_boundary=True)
                        if any(
                            _is_installed_browser_exe(a.exe)
                            or (bool(a.exe) and _is_electron_comm(a.comm, a.exe, a.cmdline))
                            or _is_trusted_ai_agent_node(a)
                            for a in n_anc
                            if a.pid != n.pid
                        ):
                            continue
                    memfd_hit = (n, ev)
            elif ev.kind == "exec":
                if _is_real_memfd_exec(ev, n.exe):
                    memfd_exec_hit = (n, ev)

        # Direct memfd: execution bypasses any memfd-name exemption
        if memfd_hit is None and memfd_exec_hit is None:
            return

        for n, ev in tree_events:
            if memfd_hit is not None and ev is memfd_hit[1]:
                continue
            if ev.kind == "connect" and _is_outbound_connect(ev.detail, ev.meta):
                c_l = _norm_comm(n.comm)
                is_exempt_conn = (
                    _is_browser_comm(n.comm, n.exe)
                    or c_l in ELECTRON_HELPER_COMMS
                    or (c_l in AI_AGENT_COMMS and memfd_exec_hit is None)
                )
                if (not is_exempt_conn and (_is_public_connect(ev.detail, ev.meta) or memfd_exec_hit is not None)) or memfd_exec_hit is not None:
                    follow_hit = (n, ev)
                    break
            elif ev.kind == "ptrace":
                if _norm_comm(n.comm) not in DEBUGGER_COMMS or _is_tmp_or_memfd_exe(n.exe):
                    follow_hit = (n, ev)
                    break
            elif ev.kind == "cred_open":
                path = str(ev.meta.get("path") or ev.detail)
                cat = _classify_cred_path(path)
                if cat and not _is_exempt_cred_access(n.comm, n.exe, n.cmdline, path, cat):
                    follow_hit = (n, ev)
                    break
            elif ev.kind == "exec" and _is_suspicious_exec_after_memfd(ev):
                if memfd_hit is not None or (memfd_exec_hit is not None and ev is not memfd_exec_hit[1]):
                    follow_hit = (n, ev)
                    break

        if memfd_hit is not None and follow_hit is not None:
            m_node, m_ev = memfd_hit
            f_node, f_ev = follow_hit
            trigger_node = f_node if f_ev.ts >= m_ev.ts else m_node
            self._emit_once(
                alerts,
                now,
                rule="fileless_memfd_exec_or_c2",
                severity="alert",
                score=0.94,
                root_pid=tree_root.pid,
                pid=trigger_node.pid,
                comm=trigger_node.comm,
                evidence=(
                    f"fileless memfd '{m_ev.detail or 'anon'}' by '{m_node.comm}' + "
                    f"{f_ev.kind} ({f_ev.detail or f_node.comm}) by '{f_node.comm}'"
                ),
                events=[_fmt_ev(m_ev), _fmt_ev(f_ev)],
            )
        elif memfd_exec_hit is not None and follow_hit is not None:
            m_node, m_ev = memfd_exec_hit
            f_node, f_ev = follow_hit
            self._emit_once(
                alerts,
                now,
                rule="fileless_memfd_exec_or_c2",
                severity="alert",
                score=0.94,
                root_pid=tree_root.pid,
                pid=f_node.pid,
                comm=f_node.comm,
                evidence=(
                    f"memfd exec '{m_ev.detail or m_node.exe}' + "
                    f"{f_ev.kind} ({f_ev.detail or f_node.comm})"
                ),
                events=[_fmt_ev(m_ev), _fmt_ev(f_ev)],
            )

    # ------------------------------------------------------------------
    # Rule 6: ptrace_credential_injection (alert, 0.95)
    # ------------------------------------------------------------------

    def _is_pid_descendant(
        self,
        ancestor_pid: int,
        target_pid: int,
        target_ppid: int = 0,
        max_depth: int = 16,
    ) -> bool:
        """Return True iff target_pid (or its target_ppid fallback) descends from ancestor_pid."""
        if ancestor_pid <= 0 or target_pid <= 0 or target_pid == ancestor_pid:
            return False
        t_node = self._nodes.get(target_pid)
        if t_node is not None and t_node.ppid > 0:
            start_pid = target_pid
        else:
            start_pid = target_ppid
        if start_pid <= 0:
            return False

        cur = start_pid
        visited: set[int] = set()
        steps = 0
        while cur > 1 and cur not in visited and steps < max_depth:
            if cur == ancestor_pid:
                return True
            visited.add(cur)
            n = self._nodes.get(cur)
            if n is None:
                break
            if _norm_comm(n.comm) in TREE_BOUNDARY_COMMS:
                break
            cur = n.ppid
            steps += 1
        return False

    def _is_trusted_sandbox_supervisor_ptrace(
        self,
        node: Node,
        cur_ev: RecordedEvent,
        target_comm_l: str,
    ) -> bool:
        """
        Fail-closed exemption for a trusted AI-agent sandbox supervisor re-exec'd via
        /proc/self/exe (comm='exe') inspecting a browser process inside its own sandbox subtree.
        """
        if _norm_comm(node.comm) != "exe":
            return False
        if target_comm_l not in BROWSER_COMMS:
            return False

        raw_exe = (node.exe or "").strip()
        if (
            not raw_exe
            or not raw_exe.startswith("/")
            or "(deleted)" in raw_exe.lower()
            or _is_tmp_or_memfd_exe(raw_exe)
        ):
            return False
        norm_exe = _norm_path(raw_exe)

        parent = self._nodes.get(node.ppid)
        if parent is None:
            return False
        p_comm_l = _norm_comm(parent.comm)
        allowed_exes = TRUSTED_SANDBOX_SUPERVISOR_EXES.get(p_comm_l)
        if not allowed_exes or norm_exe not in allowed_exes:
            return False
        if parent.exe:
            p_exe_raw = parent.exe.strip()
            if (
                not p_exe_raw.startswith("/")
                or "(deleted)" in p_exe_raw.lower()
                or _is_tmp_or_memfd_exe(p_exe_raw)
                or _norm_path(p_exe_raw) not in allowed_exes
            ):
                return False

        try:
            target_pid = int(cur_ev.meta.get("target_pid") or 0)
        except (TypeError, ValueError):
            return False
        try:
            target_ppid = int(cur_ev.meta.get("target_ppid") or 0)
        except (TypeError, ValueError):
            target_ppid = 0

        return self._is_pid_descendant(node.pid, target_pid, target_ppid=target_ppid)

    def _check_ptrace_credential_injection(
        self,
        alerts: list[ChainAlert],
        node: Node,
        cur_ev: RecordedEvent,
        tree_root: Node,
        now: float,
    ) -> None:
        if cur_ev.kind != "ptrace":
            return

        target_comm = _extract_ptrace_target(cur_ev.detail, cur_ev.meta)
        t_l = _norm_comm(target_comm)
        if not t_l or t_l not in SENSITIVE_PTRACE_TARGETS:
            return

        caller_l = _norm_comm(node.comm)
        # Exempt legitimate developer debuggers (unless executing from /tmp, /dev/shm, or memfd)
        if caller_l in DEBUGGER_COMMS and not _is_tmp_or_memfd_exe(node.exe):
            return
        # Exempt browser crash-reporting helpers inspecting their own browser
        if caller_l in BROWSER_CRASH_HELPERS and t_l in BROWSER_COMMS and not _is_tmp_or_memfd_exe(node.exe):
            return
        # Exempt trusted AI-agent sandbox supervisors (e.g. /usr/bin/agy exebox) supervising
        # a browser process inside their own PID-namespace descendant subtree.
        if self._is_trusted_sandbox_supervisor_ptrace(node, cur_ev, t_l):
            return

        target_pid = cur_ev.meta.get("target_pid", "")
        t_desc = f"{target_comm}(pid={target_pid})" if target_pid else target_comm
        self._emit_once(
            alerts,
            now,
            rule="ptrace_credential_injection",
            severity="alert",
            score=0.95,
            root_pid=tree_root.pid,
            pid=node.pid,
            comm=node.comm,
            evidence=f"non-debugger '{node.comm}' ptraced sensitive target '{t_desc}'",
            events=[_fmt_ev(cur_ev)],
        )

    # ------------------------------------------------------------------
    # Rule 7: download_exec_persist (alert, 0.93) & unauthorized_kmod (alert, 0.95)
    # ------------------------------------------------------------------

    def _check_download_exec_persist_and_kmod(
        self,
        alerts: list[ChainAlert],
        node: Node,
        cur_ev: RecordedEvent,
        tree_root: Node,
        tree_events: list[tuple[Node, RecordedEvent]],
        now: float,
    ) -> None:
        # Part B: unauthorized kernel module load
        if cur_ev.kind == "kmod":
            caller_l = _norm_comm(node.comm)
            mod_name = str(cur_ev.meta.get("module") or cur_ev.detail or "unknown")
            mod_l = mod_name.strip().lower()
            is_benign_mod = (
                not _is_tmp_or_memfd_exe(node.exe)
                and any(mod_l == p or mod_l.startswith(p) for p in BENIGN_KMOD_PREFIXES)
            )
            is_trusted = (
                (caller_l in TRUSTED_KMOD_COMMS and not _is_tmp_or_memfd_exe(node.exe))
                or caller_l.startswith("kworker/")
                or is_benign_mod
            )
            if not is_trusted:
                self._emit_once(
                    alerts,
                    now,
                    rule="unauthorized_kmod",
                    severity="alert",
                    score=0.95,
                    root_pid=tree_root.pid,
                    pid=node.pid,
                    comm=node.comm,
                    evidence=f"unauthorized process '{node.comm}' requested kernel module '{mod_name}'",
                    events=[_fmt_ev(cur_ev)],
                )

        # Part A: file_event in ~/Downloads, /tmp, or /dev/shm -> exec of that path -> persist_write|connect|cred_open
        cutoff = now - self.window_s
        dropped_node: Node | None = None
        drop_rec: _FileDrop | None = None

        for n in self._subtree_nodes(tree_root.pid):
            d = self._dropped_execs.get(n.pid)
            if d is not None and d.ts >= cutoff:
                dropped_node = n
                drop_rec = d
                break

        if dropped_node is None or drop_rec is None:
            return

        # Look for stage-3 action (persist_write, outbound connect, or non-exempt cred_open)
        # strictly inside the executed dropped binary's OWN subtree (never attribute an unrelated
        # parent IDE / browser / coding agent's normal API connection to a child script!).
        dropped_subtree_events = self._recent_tree_events(dropped_node.pid, now)
        stage3: tuple[Node, RecordedEvent] | None = None
        for n, ev in dropped_subtree_events:
            if ev.ts + 1.0 < drop_rec.ts:
                continue
            if ev.kind == "persist_write":
                stage3 = (n, ev)
                break
            if ev.kind == "connect" and _is_outbound_connect(ev.detail, ev.meta):
                stage3 = (n, ev)
                break
            if ev.kind == "cred_open":
                path = str(ev.meta.get("path") or ev.detail)
                cat = _classify_cred_path(path)
                if cat and not _is_exempt_cred_access(n.comm, n.exe, n.cmdline, path, cat):
                    stage3 = (n, ev)
                    break

        if stage3 is None:
            return

        s3_node, s3_ev = stage3
        self._emit_once(
            alerts,
            now,
            rule="download_exec_persist",
            severity="alert",
            score=0.93,
            root_pid=tree_root.pid,
            pid=s3_node.pid,
            comm=s3_node.comm,
            evidence=(
                f"dropped file '{drop_rec.path}' executed by '{dropped_node.comm}' "
                f"+ {s3_ev.kind} ({s3_ev.detail or s3_node.comm})"
            ),
            events=[
                f"file_event:{drop_rec.path}",
                f"exec:{dropped_node.comm}({drop_rec.path})",
                _fmt_ev(s3_ev),
            ],
        )
