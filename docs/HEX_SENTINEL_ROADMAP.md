# Phase 7 (Queued): `hex-sentinel` — Always-On Hexagon HTP v73 Local Neural Threat Defense Engine

**Status:** Queued (Design & Kernel Probe Complete)
**Target Platform:** Omarchy Linux `7.3.6-51-omarchy` (ARM64) on Qualcomm Snapdragon X Plus (`X1P-42-100`, Hexagon HTP v73 45 TOPS INT8)
**Verified Host Security Primitives:**
- `CONFIG_BPF_SYSCALL=y` + **`CONFIG_BPF_LSM=y`** + `/sys/kernel/btf/vmlinux` (8.5 MB CO-RE BTF)
- **`CONFIG_FANOTIFY=y`** (pre-access / download file scanning)
- **`CONFIG_SECURITY_LANDLOCK=y`** (unprivileged dynamic per-process sandboxing)
- `nft` (`nftables`), `ss`, `auditctl`

---

## Core Thesis: Why the NPU Changes Endpoint Security

Traditional Linux endpoint security forces an ugly trade-off: either lightweight signature rules (`auditd`/`nftables`) that miss novel infostealers, obfuscated supply-chain scripts, C2 beacons, and prompt-injection/clipboard attacks — or heavy CPU-based EDR agents (`ClamAV`, ML scanners) that burn battery, spike fans, and steal CPU cycles during builds and gaming.

With **Qualcomm Hexagon HTP v73**, we can run **always-on, sub-millisecond INT8 neural threat detectors** in `power_saver` mode at **`<0.3 W` and `0%` Oryon CPU contention**, paired with deterministic Linux kernel sensors and an **on-demand local `Qwen3.5-2B`/`4B` NPU forensic co-pilot** — 100% offline with zero telemetry leaving the laptop.

---

## 4-Tier Defense-in-Depth Architecture

```
┌────────────────────────────────────────────────────────────────────────────┐
│ Tier 0: Deterministic Kernel & Desktop Sensors (Zero-Latency Capture)      │
│  • eBPF CO-RE / BPF_LSM ringbuf: execve lineage, memfd/fileless exec,      │
│    ptrace, credential opens (~/.ssh, ~/.gnupg, browser cookies), tcp/dns   │
│  • fanotify watcher: ~/Downloads, /tmp, /dev/shm, ~/.local/bin, USB        │
│  • User-space mode (no root needed): /proc, inotify, ss, wl-paste, journal │
└─────────────────────────────────┬──────────────────────────────────────────┘
                                  ▼ (batched event tensors via DMA-BUF)
┌────────────────────────────────────────────────────────────────────────────┐
│ Tier 1: Always-On Hexagon HTP v73 INT8 Neural Classifiers (<0.4 ms/event)  │
│  [Power: power_saver mode, <2% NPU duty cycle, strict 0 CPU fallback]      │
│  1. hex-proc-guard   — Process tree, LOLBin, npm/pip stealer, revshell     │
│  2. hex-net-beacon   — DNS DGA/phishing, C2 beacon periodicity, exfil      │
│  3. hex-bin-scan     — Static ELF/script/obfuscation classifier (2k f/s)   │
│  4. hex-clip-phish   — Clipboard hijack, Trojan-Source Unicode, prompt-inj │
└─────────────────────────────────┬──────────────────────────────────────────┘
                                  ▼ (only when alert score >= threshold)
┌────────────────────────────────────────────────────────────────────────────┐
│ Tier 2: On-Demand Local NPU Forensic Triage (Qwen3.5-2B/4B on HTP0)        │
│  • 0 W idle; wakes via CdspBigBankGuard at 3,104 t/s prefill (<1 s)        │
│  • Deobfuscates suspicious shell/Python/JS, explains full attack chain,    │
│    distinguishes real threats from benign dev builds, emits exact fix      │
└─────────────────────────────────┬──────────────────────────────────────────┘
                                  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ Tier 3: Graduated Containment & Omarchy Desktop Integration                │
│  • Mode 1 (Default): Observe & Explain — desktop alert + Omarchy bar icon  │
│  • Mode 2 (Guard):   Auto-SIGSTOP offending PID + ephemeral nftables drop  │
│                      + Landlock sandbox (`hex-sandbox`) for downloads      │
│  • Mode 3 (Enforce): Opt-in BPF_LSM deny rules for credential vault theft  │
│                      (strict allowlist-first, fail-open safety guarantee)  │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## Implementation Milestones (Ready to Execute When Activated)

### Milestone 7.1 — Sensor Bus & Zero-Root Telemetry Collector (`src/sentinel/`)
- Build `hex-sentinel-sensors`: dual-mode collector supporting:
  - **Unprivileged Mode (default):** `/proc` process-tree diff + `inotify` (`~/Downloads`, `/tmp`, `~/.ssh`, `~/.config/autostart`) + `ss`/socket snapshot + `wl-paste --watch` clipboard monitor + `journald` auth watcher.
  - **Privileged eBPF CO-RE Mode (optional root daemon):** CO-RE eBPF programs (`execve`, `file_open` on credential vaults, `tcp_v4/v6_connect`, `ptrace`, `memfd_create`) compiled against `/sys/kernel/btf/vmlinux` streaming into a lock-free ring buffer.

### Milestone 7.2 — Four Calibrated INT8 Hexagon HTP v73 Threat Models (`models/sentinel/`)
- All models obey our verified QAIRT 2.52 HTP v73 rules (`W >= 4`, strict `disable_cpu_ep_fallback=1`, cached QNN context binaries with `<10 ms` warm load, automated CPU-vs-QNN parity checks):
  1. **`hex_proc_guard_int8.onnx`:** Scores process lineage + argv n-grams + entropy + sensitive-path flags (`<0.3 ms` P50). Trained on benign Arch/Omarchy developer workflows (compilers, git, python, browsers, agents) vs real LOLBin / reverse shell / credential-stealer / supply-chain patterns.
  2. **`hex_net_beacon_int8.onnx`:** Scores DNS domain character distributions (DGA / homograph / phishing) + periodic outbound beacon intervals + egress burst ratios (`<0.2 ms` P50).
  3. **`hex_bin_scan_int8.onnx`:** Scores ELF section entropy, suspicious imports (`ptrace`, `memfd_create`, `socket`+`dup2`+`execve`), packed binaries, and obfuscated base64/eval/hex shell/Python/JS scripts (`<0.5 ms` per file).
  4. **`hex_clip_phish_int8.onnx`:** Real-time clipboard & prompt-injection detector catching crypto address swaps, invisible bidi/zero-width Unicode (`Trojan Source`), obfuscated `curl|bash`, and indirect prompt injection payloads (`<0.3 ms` P50).

### Milestone 7.3 — Local NPU Forensic Triage & Containment Engine (`tools/hex-sentinel`)
- Integrates `CdspBigBankGuard` + `Qwen3.5-2B-Q4_0` (or `4B`) on `HTP0` for sub-second offline forensic explanations when Tier 1 raises an alert.
- Implements **`hex-sandbox`** (`CONFIG_SECURITY_LANDLOCK=y` wrapper) to run untrusted binaries/scripts from `~/Downloads` with read-only system access and blocked `~/.ssh`/`~/.gnupg`/browser-profile access.
- Implements optional `SIGSTOP` quarantine + ephemeral `nftables` set drop + signed SQLite forensic audit log.

### Milestone 7.4 — Omarchy Bar Shield Plugin (`omarchy-plugin/cyberzensec.sentinel/`) & Red-Team Verification Suite
- Live Omarchy bar shield widget showing threat status (`Clean / Watching / Alert`), events/sec scanned on Hexagon HTP v73, NPU duty %, and interactive incident popup with "Allowlist", "Freeze PID", or "Inspect Forensics".
- **Safe Red-Team Self-Test Harness (`tests/test_sentinel_redteam.py`):** Simulates benign developer noise (false-positive check: `gcc`, `git`, `pytest`, `curl` to mirrors) vs benign-safe threat simulations (EICAR-style obfuscated `base64 | sh`, fake DGA domains, simulated `~/.ssh` read probe, Trojan Source Unicode string, simulated clipboard hijack) — proving detection recall, near-zero false positives, `<1 ms` NPU latency, and `<2%` NPU duty cycle via `hexstat`.

---

## Safety Principles
1. **Never brick the desktop:** Enforcement is strictly **Observe-First** by default; blocking/containment uses explicit allowlists for system/dev tools and fails open if the daemon restarts.
2. **100% Local & Private:** Process arguments, clipboard contents, file scans, and LLM forensic explanations never leave the laptop.
3. **Zero CPU / Battery Tax:** All continuous scoring runs on Hexagon HTP v73 in `power_saver` mode (`<0.3 W`), waking full `burst` HTP0 LLM triage only on genuine high-confidence alerts.
