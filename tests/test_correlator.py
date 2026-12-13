#!/usr/bin/env python3
"""
test_correlator.py — Comprehensive Unit & False-Positive Test Suite for KillChainCorrelator

Covers:
  - Bounded process-tree graph, lineage reconstruction, PID reuse, 10-min pruning, size cap,
    sliding-window expiry, per-(root_pid, rule) dedup, and tree-boundary isolation.
  - All 7 multi-step kill-chain rules (+ unauthorized_kmod) with true-positive attack sequences
    AND zero false positives on realistic developer, browser, debugger, and AI-agent workflows.
"""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src" / "sentinel"))

from correlator import ChainAlert, KillChainCorrelator


def _rules(alerts: list[ChainAlert]) -> set[str]:
    return {a.rule for a in alerts}


class TestCorrelatorGraphAndBounds(unittest.TestCase):
    def test_lineage_order_depth_and_unknown_pid(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=100, ppid=1, comm="npm", detail="npm install", meta={"ts": t})
        c.record_event("exec", pid=101, ppid=100, comm="node", detail="node postinstall.js", meta={"ts": t + 1})
        c.record_event("exec", pid=102, ppid=101, comm="bash", detail="bash -c ...", meta={"ts": t + 2})
        c.record_event("exec", pid=103, ppid=102, comm="curl", detail="curl https://example.com", meta={"ts": t + 3})

        self.assertEqual(c.get_lineage(103), ["npm", "node", "bash", "curl"])
        self.assertEqual(c.get_lineage(103, max_depth=2), ["bash", "curl"])
        self.assertEqual(c.get_lineage(999999), [])
        st = c.stats()
        self.assertEqual(st["active_trees"], 1)
        self.assertEqual(st["chains_triggered"], 0)

    def test_pruning_older_than_10_minutes_and_table_cap(self):
        c = KillChainCorrelator(window_s=60.0, max_node_age_s=600.0, max_nodes=25)
        t0 = 1_700_000_000.0

        # Insert 10 nodes at t0
        for i in range(10):
            c.record_event("exec", pid=100 + i, ppid=1, comm=f"proc{i}", meta={"ts": t0})
        self.assertEqual(c.stats()["active_trees"], 10)

        # Advance past 10 minutes (601s) and record a fresh process -> old 10 pruned automatically
        c.record_event("exec", pid=900, ppid=1, comm="fresh", meta={"ts": t0 + 601.0})
        self.assertEqual(c.get_lineage(100), [])
        self.assertEqual(c.get_lineage(900), ["fresh"])
        self.assertEqual(c.stats()["active_trees"], 1)

        # Exceed max_nodes=25 within the same minute -> table stays strictly bounded
        for i in range(60):
            c.record_event("exec", pid=2000 + i, ppid=1, comm=f"worker{i}", meta={"ts": t0 + 602.0 + i * 0.1})
        self.assertLessEqual(len(c._nodes), 25)
        self.assertEqual(c.get_lineage(2059), ["worker59"])

    def test_window_expiration_and_dedup(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0

        # Outside window: cred_open at t+1, connect at t+65 (delta 64s > 60s) -> must NOT correlate
        c.record_event("exec", pid=500, ppid=1, comm="python3", meta={"ts": t})
        c.record_event("cred_open", pid=500, ppid=1, comm="python3", detail=".ssh/id_ed25519", meta={"ts": t + 1})
        alerts = c.record_event(
            "connect", pid=500, ppid=1, comm="python3", detail="198.51.100.10:443", meta={"ts": t + 65}
        )
        self.assertEqual(alerts, [])

        # Fresh process within window: cred_open + connect fires ONCE, second connect within window is deduped
        c.record_event("exec", pid=501, ppid=1, comm="python3", meta={"ts": t + 70})
        c.record_event("cred_open", pid=501, ppid=1, comm="python3", detail=".ssh/id_ed25519", meta={"ts": t + 71})
        a1 = c.record_event(
            "connect", pid=501, ppid=1, comm="python3", detail="198.51.100.10:443", meta={"ts": t + 72}
        )
        self.assertIn("cred_theft_and_exfil", _rules(a1))
        a2 = c.record_event(
            "connect", pid=501, ppid=1, comm="python3", detail="198.51.100.11:443", meta={"ts": t + 75}
        )
        self.assertEqual(a2, [])
        self.assertEqual(c.stats()["chains_triggered"], 1)

        # After dedup window expires (t + 72 + 65 = t + 137), a new sequence can fire again
        c.record_event("cred_open", pid=501, ppid=1, comm="python3", detail=".ssh/id_rsa", meta={"ts": t + 136})
        a3 = c.record_event(
            "connect", pid=501, ppid=1, comm="python3", detail="198.51.100.12:443", meta={"ts": t + 138}
        )
        self.assertIn("cred_theft_and_exfil", _rules(a3))
        self.assertEqual(c.stats()["chains_triggered"], 2)

    def test_pcomm_parent_stub_and_cycle_safety(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        # Parent pid=9000 wasn't seen before, but eBPF exec supplies pcomm="npm"
        c.record_event(
            "exec", pid=9001, ppid=9000, comm="sh", detail="sh -c postinstall",
            meta={"ts": t, "pcomm": "npm"},
        )
        self.assertEqual(c.get_lineage(9001), ["npm", "sh"])
        alerts = c.record_event(
            "cred_open", pid=9001, ppid=9000, comm="sh", detail=".ssh/id_ed25519", meta={"ts": t + 1}
        )
        self.assertIn("supply_chain_vault_theft", _rules(alerts))

        # Cycle safety: synthetic ppid loop must never infinite-loop
        c._nodes[9000].ppid = 9001
        lin = c.get_lineage(9001, max_depth=8)
        self.assertEqual(lin, ["npm", "sh"])

    def test_pid_zero_events_and_boundary_isolation(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0

        # pid=0 events (inotify, resolved DNS, clipboard) must not create fake pid 0 tree
        self.assertEqual(c.record_event("dns", pid=0, detail="api.github.com", meta={"ts": t}), [])
        self.assertEqual(c.record_event("clip", pid=0, detail="hello world", meta={"ts": t + 1}), [])
        self.assertEqual(c.record_event("file_event", pid=0, detail="/tmp/notes.txt", meta={"ts": t + 2}), [])
        self.assertNotIn(0, c._nodes)
        self.assertEqual(c.stats()["active_trees"], 0)

        # Separate terminal tabs under ghostty must NOT cross-correlate
        c.record_event("exec", pid=10, ppid=1, comm="ghostty", meta={"ts": t})
        c.record_event("exec", pid=11, ppid=10, comm="zsh", meta={"ts": t + 1})
        c.record_event("exec", pid=12, ppid=10, comm="zsh", meta={"ts": t + 1})
        c.record_event("exec", pid=21, ppid=11, comm="cat", meta={"ts": t + 2})
        c.record_event("cred_open", pid=21, ppid=11, comm="cat", detail=".ssh/id_ed25519", meta={"ts": t + 3})
        c.record_event("exec", pid=22, ppid=12, comm="curl", meta={"ts": t + 4})
        alerts = c.record_event(
            "connect", pid=22, ppid=12, comm="curl", detail="198.51.100.5:443", meta={"ts": t + 5}
        )
        self.assertEqual(alerts, [])
        self.assertEqual(c.stats()["active_trees"], 2)

    def test_pid_reuse_resets_stale_events(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=700, ppid=50, comm="cat", meta={"ts": t})
        c.record_event("cred_open", pid=700, ppid=50, comm="cat", detail=".ssh/id_rsa", meta={"ts": t + 1})
        # PID 700 recycled under a different parent ppid=99 as curl
        c.record_event("exec", pid=700, ppid=99, comm="curl", detail="/usr/bin/curl https://example.com", meta={"ts": t + 5})
        alerts = c.record_event("connect", pid=700, ppid=99, comm="curl", detail="198.51.100.9:443", meta={"ts": t + 6})
        self.assertEqual(alerts, [])


class TestRule1SupplyChainVaultTheft(unittest.TestCase):
    def test_tp_npm_postinstall_ssh_theft(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=100, ppid=1, comm="npm", detail="npm install evil-pkg", meta={"ts": t})
        c.record_event("exec", pid=101, ppid=100, comm="node", detail="node postinstall.js", meta={"ts": t + 1})
        c.record_event("exec", pid=102, ppid=101, comm="bash", detail="bash -c exfil", meta={"ts": t + 2})
        alerts = c.record_event(
            "cred_open", pid=103, ppid=102, comm="cat", detail="/home/user/.ssh/id_ed25519", meta={"ts": t + 3}
        )
        self.assertIn("supply_chain_vault_theft", _rules(alerts))
        a = next(x for x in alerts if x.rule == "supply_chain_vault_theft")
        self.assertEqual(a.severity, "alert")
        self.assertAlmostEqual(a.score, 0.96, places=2)
        self.assertEqual(a.root_pid, 100)
        self.assertEqual(a.pid, 103)
        self.assertEqual(a.lineage, ["npm", "node", "bash", "cat"])

    def test_tp_pip_with_external_connect_boosts_score(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=200, ppid=1, comm="pip3", detail="pip3 install shadypkg", meta={"ts": t})
        c.record_event("exec", pid=201, ppid=200, comm="python3", detail="python3 setup.py install", meta={"ts": t + 1})
        c.record_event(
            "connect", pid=201, ppid=200, comm="python3",
            meta={"ts": t + 2, "dst_ip": "198.51.100.42", "dport": 443},
        )
        alerts = c.record_event(
            "cred_open", pid=201, ppid=200, comm="python3", detail=".aws/credentials", meta={"ts": t + 3}
        )
        by_rule = {a.rule: a for a in alerts}
        self.assertIn("supply_chain_vault_theft", by_rule)
        self.assertIn("cred_theft_and_exfil", by_rule)
        self.assertGreaterEqual(by_rule["supply_chain_vault_theft"].score, 0.98)

    def test_tp_cargo_cmdline_vault_read(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=300, ppid=1, comm="cargo", detail="cargo build", meta={"ts": t})
        alerts = c.record_event(
            "exec", pid=301, ppid=300, comm="sh",
            detail="sh -c cat ~/.ssh/id_rsa | base64", meta={"ts": t + 1}
        )
        self.assertIn("supply_chain_vault_theft", _rules(alerts))

    def test_fp_benign_npm_build_without_cred_access(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        self.assertEqual(c.record_event("exec", pid=400, ppid=1, comm="npm", detail="npm run build", meta={"ts": t}), [])
        # npm reading its own .npmrc is normal!
        self.assertEqual(
            c.record_event("cred_open", pid=400, ppid=1, comm="npm", detail="/home/user/.npmrc", meta={"ts": t + 1}),
            [],
        )
        self.assertEqual(c.record_event("exec", pid=401, ppid=400, comm="node", detail="node vite build", meta={"ts": t + 2}), [])
        self.assertEqual(
            c.record_event("connect", pid=401, ppid=400, comm="node", detail="104.16.25.34:443", meta={"ts": t + 3}),
            [],
        )
        self.assertEqual(c.stats()["chains_triggered"], 0)

    def test_fp_benign_cargo_git_ssh_fetch(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=450, ppid=1, comm="cargo", detail="cargo fetch", meta={"ts": t})
        c.record_event("exec", pid=451, ppid=450, comm="git", detail="git clone git@github.com:org/repo.git", meta={"ts": t + 1})
        c.record_event("exec", pid=452, ppid=451, comm="ssh", detail="ssh git@github.com", meta={"ts": t + 2})
        self.assertEqual(
            c.record_event("cred_open", pid=452, ppid=451, comm="ssh", detail=".ssh/id_ed25519", meta={"ts": t + 3}),
            [],
        )
        self.assertEqual(
            c.record_event("connect", pid=452, ppid=451, comm="ssh", detail="140.82.121.4:22", meta={"ts": t + 4}),
            [],
        )


class TestRule2AgentVaultGuard(unittest.TestCase):
    def test_tp_claude_child_reads_ssh_key(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=100, ppid=1, comm="claude", detail="claude", meta={"ts": t})
        c.record_event("exec", pid=101, ppid=100, comm="bash", detail="bash -c cat ~/.ssh/id_ed25519", meta={"ts": t + 1})
        alerts = c.record_event(
            "cred_open", pid=102, ppid=101, comm="cat", detail=".ssh/id_ed25519", meta={"ts": t + 2}
        )
        self.assertIn("agent_vault_guard", _rules(alerts))
        a = next(x for x in alerts if x.rule == "agent_vault_guard")
        self.assertEqual(a.severity, "alert")
        self.assertAlmostEqual(a.score, 0.88, places=2)
        self.assertEqual(a.lineage, ["claude", "bash", "cat"])

    def test_tp_mcp_server_reads_aws_and_browser_vault(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event(
            "exec", pid=200, ppid=1, comm="node",
            detail="node /opt/mcp/mcp-server-filesystem/index.js", meta={"ts": t},
        )
        alerts = c.record_event(
            "cred_open", pid=201, ppid=200, comm="python3", detail=".aws/credentials", meta={"ts": t + 1}
        )
        self.assertIn("agent_vault_guard", _rules(alerts))

        # Separate Electron agent whose child steals Chrome Login Data
        c.record_event("exec", pid=300, ppid=1, comm="antigravity", meta={"ts": t, "exe": "/opt/antigravity/antigravity"})
        alerts2 = c.record_event(
            "cred_open", pid=301, ppid=300, comm="python3",
            detail="/home/user/.config/google-chrome/Default/Login Data", meta={"ts": t + 2},
        )
        self.assertIn("agent_vault_guard", _rules(alerts2))

        # Direct mcp-server comm + @modelcontextprotocol/ npx server + aws CLI warn
        c.record_event("exec", pid=310, ppid=1, comm="mcp-server", meta={"ts": t})
        alerts3 = c.record_event("cred_open", pid=311, ppid=310, comm="cat", detail=".ssh/id_rsa", meta={"ts": t + 1})
        self.assertIn("agent_vault_guard", _rules(alerts3))

        c.record_event("exec", pid=320, ppid=1, comm="claude", meta={"ts": t})
        alerts4 = c.record_event("cred_open", pid=321, ppid=320, comm="aws", detail=".aws/credentials", meta={"ts": t + 1})
        self.assertIn("agent_vault_guard", _rules(alerts4))
        self.assertEqual(alerts4[0].severity, "warn")

    def test_tp_opencode_etc_shadow_and_cursor_gnupg(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=400, ppid=1, comm="opencode", meta={"ts": t})
        a1 = c.record_event("cred_open", pid=401, ppid=400, comm="python3", detail="etc/shadow", meta={"ts": t + 1})
        self.assertIn("agent_vault_guard", _rules(a1))

        c.record_event("exec", pid=500, ppid=1, comm="cursor", meta={"ts": t})
        a2 = c.record_event(
            "cred_open", pid=501, ppid=500, comm="sh", detail="/home/user/.gnupg/secring.gpg", meta={"ts": t + 1}
        )
        self.assertIn("agent_vault_guard", _rules(a2))

    def test_fp_benign_git_ssh_gpg_gh_under_agent(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=600, ppid=1, comm="claude", meta={"ts": t})
        c.record_event("exec", pid=601, ppid=600, comm="bash", meta={"ts": t + 1})
        c.record_event("exec", pid=602, ppid=601, comm="git", detail="git push origin main", meta={"ts": t + 2})
        c.record_event("exec", pid=603, ppid=602, comm="ssh", detail="ssh git@github.com", meta={"ts": t + 3})
        self.assertEqual(
            c.record_event("cred_open", pid=603, ppid=602, comm="ssh", detail="/home/user/.ssh/id_ed25519", meta={"ts": t + 4}),
            [],
        )
        self.assertEqual(
            c.record_event("connect", pid=603, ppid=602, comm="ssh", detail="140.82.121.4:22", meta={"ts": t + 5}),
            [],
        )
        self.assertEqual(
            c.record_event("cred_open", pid=604, ppid=601, comm="gpg", detail="/home/user/.gnupg/pubring.kbx", meta={"ts": t + 6}),
            [],
        )
        self.assertEqual(
            c.record_event("cred_open", pid=605, ppid=601, comm="gh", detail=".ssh/id_ed25519", meta={"ts": t + 7}),
            [],
        )
        # Public key (.pub) is not a private secret
        self.assertEqual(
            c.record_event("cred_open", pid=606, ppid=601, comm="cat", detail="/home/user/.ssh/id_ed25519.pub", meta={"ts": t + 8}),
            [],
        )
        self.assertEqual(c.stats()["chains_triggered"], 0)

    def test_fp_benign_electron_agent_opening_own_profile(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=700, ppid=1, comm="t3code", meta={"ts": t, "exe": "/opt/t3code/t3code"})
        c.record_event(
            "exec", pid=701, ppid=700, comm="t3code",
            detail="/opt/t3code/t3code --type=utility --utility-sub-type=network.mojom.NetworkService",
            meta={"ts": t + 1, "exe": "/opt/t3code/t3code"},
        )
        self.assertEqual(
            c.record_event("cred_open", pid=701, ppid=700, comm="t3code", detail="Network/Cookies", meta={"ts": t + 2}),
            [],
        )
        self.assertEqual(
            c.record_event(
                "cred_open", pid=702, ppid=700, comm="NetworkService",
                detail="/home/user/.config/t3code/Default/Cookies", meta={"ts": t + 3},
            ),
            [],
        )
        self.assertEqual(c.stats()["chains_triggered"], 0)


class TestRule3CredTheftAndExfil(unittest.TestCase):
    def test_tp_same_tree_cred_open_plus_public_connect(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=100, ppid=1, comm="bash", detail="bash /tmp/steal.sh", meta={"ts": t})
        c.record_event("cred_open", pid=101, ppid=100, comm="cat", detail=".ssh/id_ed25519", meta={"ts": t + 1})
        alerts = c.record_event(
            "connect", pid=102, ppid=100, comm="curl",
            meta={"ts": t + 2, "dst_ip": "198.51.100.99", "dport": 443},
        )
        self.assertIn("cred_theft_and_exfil", _rules(alerts))
        a = next(x for x in alerts if x.rule == "cred_theft_and_exfil")
        self.assertEqual(a.severity, "alert")
        self.assertAlmostEqual(a.score, 0.95, places=2)

    def test_tp_reverse_order_connect_then_cred_open(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=150, ppid=1, comm="python3", meta={"ts": t})
        self.assertEqual(
            c.record_event("connect", pid=150, ppid=1, comm="python3", detail="203.0.113.5:8443", meta={"ts": t + 1}),
            [],
        )
        alerts = c.record_event(
            "cred_open", pid=150, ppid=1, comm="python3", detail="/home/user/.ssh/id_rsa", meta={"ts": t + 3}
        )
        self.assertIn("cred_theft_and_exfil", _rules(alerts))

    def test_fp_private_rfc1918_and_tailscale_connect(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=200, ppid=1, comm="python3", meta={"ts": t})
        c.record_event("cred_open", pid=200, ppid=1, comm="python3", detail=".aws/credentials", meta={"ts": t + 1})
        for idx, ip in enumerate(("192.168.1.50", "10.0.0.12", "172.16.5.4", "100.64.25.8", "fd7a:115c:a1e0::1", "127.0.0.1")):
            alerts = c.record_event(
                "connect", pid=200, ppid=1, comm="python3",
                meta={"ts": t + 2 + idx, "dst_ip": ip, "dport": 443},
            )
            self.assertEqual(alerts, [], f"Unexpected alert on private/Tailscale IP {ip}")

    def test_fp_legitimate_browser_cookies_and_network(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=300, ppid=1, comm="chrome", meta={"ts": t, "exe": "/usr/bin/chrome"})
        self.assertEqual(
            c.record_event("cred_open", pid=300, ppid=1, comm="chrome", detail="Default/Login Data", meta={"ts": t + 1}),
            [],
        )
        self.assertEqual(
            c.record_event("connect", pid=300, ppid=1, comm="chrome", detail="142.250.80.46:443", meta={"ts": t + 2}),
            [],
        )


class TestRule4BrowserToShellChain(unittest.TestCase):
    def test_tp_browser_spawns_shell_and_connects_or_persists(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=100, ppid=1, comm="chromium", meta={"ts": t, "exe": "/usr/bin/chromium"})
        c.record_event("exec", pid=101, ppid=100, comm="bash", detail="bash -c curl ...", meta={"ts": t + 1})
        c.record_event("exec", pid=102, ppid=101, comm="curl", detail="curl http://198.51.100.7/p", meta={"ts": t + 2})
        alerts = c.record_event(
            "connect", pid=102, ppid=101, comm="curl", detail="198.51.100.7:80", meta={"ts": t + 3}
        )
        self.assertIn("browser_to_shell_chain", _rules(alerts))
        a = next(x for x in alerts if x.rule == "browser_to_shell_chain")
        self.assertEqual(a.severity, "alert")
        self.assertAlmostEqual(a.score, 0.92, places=2)
        self.assertEqual(a.lineage, ["chromium", "bash", "curl"])

        # Firefox -> sh -> persist_write
        c.record_event("exec", pid=200, ppid=1, comm="firefox", meta={"ts": t})
        c.record_event("exec", pid=201, ppid=200, comm="sh", meta={"ts": t + 1})
        alerts2 = c.record_event(
            "persist_write", pid=201, ppid=200, comm="sh", detail="user/evil.service", meta={"ts": t + 2}
        )
        self.assertIn("browser_to_shell_chain", _rules(alerts2))

    def test_fp_browser_network_plus_idle_shell_helper(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=300, ppid=1, comm="chrome", meta={"ts": t, "exe": "/usr/bin/chrome"})
        c.record_event("connect", pid=300, ppid=1, comm="chrome", detail="142.250.80.46:443", meta={"ts": t + 1})
        # Benign xdg-open shell spawned by browser that does NO connect/memfd/persist_write/cred_open
        alerts = c.record_event("exec", pid=301, ppid=300, comm="sh", detail="sh /usr/bin/xdg-open https://docs", meta={"ts": t + 2})
        self.assertEqual(alerts, [])


class TestRule5FilelessMemfd(unittest.TestCase):
    def test_tp_memfd_plus_connect_and_memfd_exec(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("exec", pid=100, ppid=1, comm="python3", detail="python3 loader.py", meta={"ts": t})
        c.record_event("memfd", pid=100, ppid=1, comm="python3", detail="stage2_elf", meta={"ts": t + 1, "name": "stage2_elf"})
        alerts = c.record_event(
            "connect", pid=100, ppid=1, comm="python3", detail="198.51.100.55:4444", meta={"ts": t + 2}
        )
        self.assertIn("fileless_memfd_exec_or_c2", _rules(alerts))
        a = next(x for x in alerts if x.rule == "fileless_memfd_exec_or_c2")
        self.assertEqual(a.severity, "alert")
        self.assertAlmostEqual(a.score, 0.94, places=2)

        # memfd_create + fexecve / memfd: exec
        c.record_event("exec", pid=200, ppid=1, comm="dropper", meta={"ts": t})
        c.record_event("memfd", pid=200, ppid=1, comm="dropper", detail="jit_blob", meta={"ts": t + 1})
        alerts2 = c.record_event(
            "exec", pid=201, ppid=200, comm="jit_blob", detail="memfd:jit_blob",
            meta={"ts": t + 2, "exe": "memfd:jit_blob", "is_memfd": True},
        )
        self.assertIn("fileless_memfd_exec_or_c2", _rules(alerts2))

        # memfd_create + ptrace + cred_open
        c.record_event("exec", pid=250, ppid=1, comm="loader", meta={"ts": t})
        c.record_event("memfd", pid=250, ppid=1, comm="loader", detail="stage", meta={"ts": t + 1})
        alerts3 = c.record_event(
            "ptrace", pid=250, ppid=1, comm="loader",
            meta={"ts": t + 2, "target_pid": 999, "target_comm": "ssh-agent"},
        )
        self.assertIn("fileless_memfd_exec_or_c2", _rules(alerts3))
        self.assertIn("ptrace_credential_injection", _rules(alerts3))

    def test_fp_benign_chrome_mesa_wayland_pipewire_xwayland_memfd(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        benign_cases = [
            (300, "chrome", "/usr/bin/chrome", "mojo_shared_memory"),
            (301, "firefox", "/usr/bin/firefox", "mozilla-ipc"),
            (302, "pipewire", "/usr/bin/pipewire", "pipewire-memfd"),
            (303, "pulseaudio", "/usr/bin/pulseaudio", "pulseaudio"),
            (304, "Xwayland", "/usr/bin/Xwayland", "xshmfence"),
            (305, "glxgears", "/usr/bin/glxgears", "mesa_shader_cache"),
            (306, "my_wayland_app", "/usr/bin/my_wayland_app", "wayland-shm"),
        ]
        for pid, comm, exe, mname in benign_cases:
            c.record_event("exec", pid=pid, ppid=1, comm=comm, meta={"ts": t, "exe": exe})
            c.record_event("memfd", pid=pid, ppid=1, comm=comm, detail=mname, meta={"ts": t + 1, "name": mname})
            alerts = c.record_event("connect", pid=pid, ppid=1, comm=comm, detail="142.250.80.46:443", meta={"ts": t + 2})
            self.assertEqual(alerts, [], f"False positive on benign memfd for {comm}/{mname}")


class TestRule6PtraceCredentialInjection(unittest.TestCase):
    def test_tp_non_debugger_ptrace_sensitive_targets(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        for idx, target in enumerate(("ssh-agent", "gpg-agent", "chrome", "keepassxc", "gnome-keyring-d", "sshd", "sudo")):
            pid = 400 + idx
            alerts = c.record_event(
                "ptrace", pid=pid, ppid=1, comm="injector",
                meta={"ts": t + idx, "target_pid": 900 + idx, "target_comm": target},
            )
            self.assertIn("ptrace_credential_injection", _rules(alerts), f"Missed ptrace on {target}")
            a = next(x for x in alerts if x.rule == "ptrace_credential_injection")
            self.assertEqual(a.severity, "alert")
            self.assertAlmostEqual(a.score, 0.95, places=2)

        # Fake debugger binary placed in /tmp/gdb must STILL alert!
        c.record_event("exec", pid=499, ppid=1, comm="gdb", meta={"ts": t, "exe": "/tmp/gdb"})
        fake_alerts = c.record_event(
            "ptrace", pid=499, ppid=1, comm="gdb",
            meta={"ts": t + 1, "target_pid": 888, "target_comm": "ssh-agent"},
        )
        self.assertIn("ptrace_credential_injection", _rules(fake_alerts))

    def test_fp_benign_gdb_lldb_strace_and_non_sensitive_ptrace(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        for idx, dbg in enumerate(("gdb", "lldb", "strace")):
            pid = 500 + idx
            c.record_event("exec", pid=pid, ppid=1, comm=dbg, meta={"ts": t, "exe": f"/usr/bin/{dbg}"})
            self.assertEqual(
                c.record_event(
                    "ptrace", pid=pid, ppid=1, comm=dbg,
                    meta={"ts": t + 1, "target_pid": 1234, "target_comm": "chrome"},
                ),
                [],
            )
            self.assertEqual(
                c.record_event(
                    "ptrace", pid=pid, ppid=1, comm=dbg,
                    meta={"ts": t + 2, "target_pid": 1235, "target_comm": "my_binary"},
                ),
                [],
            )
        # Non-debugger ptracing an ordinary non-sensitive process
        self.assertEqual(
            c.record_event(
                "ptrace", pid=550, ppid=1, comm="custom_tool",
                meta={"ts": t + 3, "target_pid": 1236, "target_comm": "unit_test_bin"},
            ),
            [],
        )
        # Chromium crashpad helper inspecting chrome
        self.assertEqual(
            c.record_event(
                "ptrace", pid=551, ppid=1, comm="chrome_crashpad",
                meta={"ts": t + 4, "target_pid": 1237, "target_comm": "chrome"},
            ),
            [],
        )

    def test_fp_agy_exebox_sandbox_supervising_descendant_browser(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        # Live lineage: bash -> agy (/usr/bin/agy) -> exe (/usr/bin/agy) -> bash -> node -> chromium
        c.record_event("exec", pid=207980, ppid=1, comm="bash", meta={"ts": t, "exe": "/usr/bin/bash"})
        c.record_event("exec", pid=208174, ppid=207980, comm="agy", meta={"ts": t + 1, "exe": "/usr/bin/agy", "pcomm": "bash"})
        c.record_event("exec", pid=247814, ppid=208174, comm="exe", meta={"ts": t + 2, "exe": "/usr/bin/agy", "pcomm": "agy"})
        c.record_event("exec", pid=247820, ppid=247814, comm="bash", meta={"ts": t + 3, "exe": "/usr/bin/bash", "pcomm": "exe"})
        c.record_event("exec", pid=247825, ppid=247820, comm="node", meta={"ts": t + 4, "exe": "/usr/bin/node", "pcomm": "bash"})
        c.record_event("exec", pid=247961, ppid=247825, comm="chromium", meta={"ts": t + 5, "exe": "/usr/lib/chromium/chromium", "pcomm": "node"})

        # Direct descendant chromium supervised by exebox -> exempt
        self.assertEqual(
            c.record_event(
                "ptrace", pid=247814, ppid=208174, comm="exe",
                meta={"ts": t + 6, "exe": "/usr/bin/agy", "pcomm": "agy", "target_pid": 247961, "target_ppid": 247825, "target_comm": "chromium"},
            ),
            [],
        )

        # Bare-forked chromium child (not yet in _nodes) linked via target_ppid -> exempt
        self.assertEqual(
            c.record_event(
                "ptrace", pid=247814, ppid=208174, comm="exe",
                meta={"ts": t + 7, "exe": "/usr/bin/agy", "pcomm": "agy", "target_pid": 247999, "target_ppid": 247961, "target_comm": "chromium"},
            ),
            [],
        )

        # Parent agy present only as stub (created from pcomm after daemon restart/prune) -> exempt
        c.record_event("exec", pid=347814, ppid=308174, comm="exe", meta={"ts": t + 8, "exe": "/usr/bin/agy", "pcomm": "agy"})
        c.record_event("exec", pid=347961, ppid=347814, comm="chromium", meta={"ts": t + 9, "exe": "/usr/lib/chromium/chromium", "pcomm": "exe"})
        self.assertEqual(
            c.record_event(
                "ptrace", pid=347814, ppid=308174, comm="exe",
                meta={"ts": t + 10, "exe": "/usr/bin/agy", "pcomm": "agy", "target_pid": 347961, "target_ppid": 347814, "target_comm": "chromium"},
            ),
            [],
        )

    def test_tp_agy_exebox_exemption_fails_closed_on_abuse(self):
        t = 1_700_000_000.0

        # 1. Cross-tree attach: genuine agy -> exe targeting unrelated host chrome MUST alert
        c1 = KillChainCorrelator(window_s=60.0)
        c1.record_event("exec", pid=1120, ppid=1, comm="systemd", meta={"ts": t, "exe": "/usr/lib/systemd/systemd"})
        c1.record_event("exec", pid=53617, ppid=1120, comm="chrome", meta={"ts": t + 1, "exe": "/opt/google/chrome/chrome", "pcomm": "systemd"})
        c1.record_event("exec", pid=208174, ppid=1, comm="agy", meta={"ts": t + 2, "exe": "/usr/bin/agy"})
        c1.record_event("exec", pid=247814, ppid=208174, comm="exe", meta={"ts": t + 3, "exe": "/usr/bin/agy", "pcomm": "agy"})
        alerts = c1.record_event(
            "ptrace", pid=247814, ppid=208174, comm="exe",
            meta={"ts": t + 4, "exe": "/usr/bin/agy", "pcomm": "agy", "target_pid": 53617, "target_ppid": 1120, "target_comm": "chrome"},
        )
        self.assertIn("ptrace_credential_injection", _rules(alerts))

        # 2. Sensitive non-browser target (ssh-agent) even inside sandbox MUST alert
        c2 = KillChainCorrelator(window_s=60.0)
        c2.record_event("exec", pid=200, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
        c2.record_event("exec", pid=300, ppid=200, comm="exe", meta={"ts": t + 1, "exe": "/usr/bin/agy", "pcomm": "agy"})
        c2.record_event("exec", pid=310, ppid=300, comm="ssh-agent", meta={"ts": t + 2, "exe": "/usr/bin/ssh-agent", "pcomm": "exe"})
        alerts2 = c2.record_event(
            "ptrace", pid=300, ppid=200, comm="exe",
            meta={"ts": t + 3, "exe": "/usr/bin/agy", "pcomm": "agy", "target_pid": 310, "target_ppid": 300, "target_comm": "ssh-agent"},
        )
        self.assertIn("ptrace_credential_injection", _rules(alerts2))

        # 3. Spoofed /tmp/exe, memfd, deleted, or unresolved /proc/self/exe MUST alert
        for idx, bad_exe in enumerate(("/tmp/exe", "memfd:payload", "/usr/bin/agy (deleted)", "/proc/self/exe", "")):
            cx = KillChainCorrelator(window_s=60.0)
            cx.record_event("exec", pid=200, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
            cx.record_event("exec", pid=300, ppid=200, comm="exe", meta={"ts": t + 1, "exe": bad_exe, "pcomm": "agy"})
            cx.record_event("exec", pid=310, ppid=300, comm="chromium", meta={"ts": t + 2, "exe": "/usr/lib/chromium/chromium", "pcomm": "exe"})
            ax = cx.record_event(
                "ptrace", pid=300, ppid=200, comm="exe",
                meta={"ts": t + 3, "exe": bad_exe, "pcomm": "agy", "target_pid": 310, "target_ppid": 300, "target_comm": "chromium"},
            )
            self.assertIn("ptrace_credential_injection", _rules(ax), f"Failed closed check for exe={bad_exe!r} (#{idx})")

        # 4. Fake parent /tmp/agy or non-agy parent MUST alert
        c4 = KillChainCorrelator(window_s=60.0)
        c4.record_event("exec", pid=210, ppid=1, comm="agy", meta={"ts": t, "exe": "/tmp/agy"})
        c4.record_event("exec", pid=315, ppid=210, comm="exe", meta={"ts": t + 1, "exe": "/usr/bin/agy", "pcomm": "agy"})
        c4.record_event("exec", pid=325, ppid=315, comm="chromium", meta={"ts": t + 2, "exe": "/usr/lib/chromium/chromium", "pcomm": "exe"})
        alerts4 = c4.record_event(
            "ptrace", pid=315, ppid=210, comm="exe",
            meta={"ts": t + 3, "exe": "/usr/bin/agy", "pcomm": "agy", "target_pid": 325, "target_ppid": 315, "target_comm": "chromium"},
        )
        self.assertIn("ptrace_credential_injection", _rules(alerts4))

        c5 = KillChainCorrelator(window_s=60.0)
        c5.record_event("exec", pid=220, ppid=1, comm="bash", meta={"ts": t, "exe": "/usr/bin/bash"})
        c5.record_event("exec", pid=325, ppid=220, comm="exe", meta={"ts": t + 1, "exe": "/usr/bin/agy", "pcomm": "bash"})
        c5.record_event("exec", pid=335, ppid=325, comm="chromium", meta={"ts": t + 2, "exe": "/usr/lib/chromium/chromium", "pcomm": "exe"})
        alerts5 = c5.record_event(
            "ptrace", pid=325, ppid=220, comm="exe",
            meta={"ts": t + 3, "exe": "/usr/bin/agy", "pcomm": "bash", "target_pid": 335, "target_ppid": 325, "target_comm": "chromium"},
        )
        self.assertIn("ptrace_credential_injection", _rules(alerts5))

        # 5. Compromised child inside sandbox (python3) ptracing descendant chromium MUST alert
        c6 = KillChainCorrelator(window_s=60.0)
        c6.record_event("exec", pid=200, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
        c6.record_event("exec", pid=300, ppid=200, comm="exe", meta={"ts": t + 1, "exe": "/usr/bin/agy", "pcomm": "agy"})
        c6.record_event("exec", pid=310, ppid=300, comm="python3", meta={"ts": t + 2, "exe": "/usr/bin/python3", "pcomm": "exe"})
        c6.record_event("exec", pid=320, ppid=310, comm="chromium", meta={"ts": t + 3, "exe": "/usr/lib/chromium/chromium", "pcomm": "python3"})
        alerts6 = c6.record_event(
            "ptrace", pid=310, ppid=300, comm="python3",
            meta={"ts": t + 4, "exe": "/usr/bin/python3", "pcomm": "exe", "target_pid": 320, "target_ppid": 310, "target_comm": "chromium"},
        )
        self.assertIn("ptrace_credential_injection", _rules(alerts6))


class TestRule7DownloadExecPersistAndKmod(unittest.TestCase):
    def test_tp_downloads_drop_exec_persist_write(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        # inotify emits pid=0 file_event
        self.assertEqual(
            c.record_event(
                "file_event", pid=0, detail="/home/user/Downloads/setup.sh",
                meta={"ts": t, "path": "/home/user/Downloads/setup.sh", "mask": "close_write"},
            ),
            [],
        )
        self.assertEqual(
            c.record_event(
                "exec", pid=600, ppid=1, comm="bash",
                detail="bash /home/user/Downloads/setup.sh", meta={"ts": t + 2},
            ),
            [],
        )
        alerts = c.record_event(
            "persist_write", pid=601, ppid=600, comm="sh",
            detail=".ssh/authorized_keys", meta={"ts": t + 3},
        )
        self.assertIn("download_exec_persist", _rules(alerts))
        a = next(x for x in alerts if x.rule == "download_exec_persist")
        self.assertEqual(a.severity, "alert")
        self.assertAlmostEqual(a.score, 0.93, places=2)

    def test_tp_dev_shm_drop_exec_connect_and_tmp_cred_open(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        c.record_event("file_event", pid=0, detail="/dev/shm/implant", meta={"ts": t})
        c.record_event("exec", pid=650, ppid=1, comm="implant", detail="/dev/shm/implant", meta={"ts": t + 1, "exe": "/dev/shm/implant"})
        alerts = c.record_event("connect", pid=650, ppid=1, comm="implant", detail="198.51.100.88:4444", meta={"ts": t + 2})
        self.assertIn("download_exec_persist", _rules(alerts))

        # /tmp script drop + python3 exec + cred_open
        c.record_event("file_event", pid=0, detail="/tmp/stealer.py", meta={"ts": t})
        c.record_event("exec", pid=660, ppid=1, comm="python3", detail="python3 /tmp/stealer.py", meta={"ts": t + 1})
        alerts2 = c.record_event("cred_open", pid=660, ppid=1, comm="python3", detail=".ssh/id_rsa", meta={"ts": t + 2})
        self.assertIn("download_exec_persist", _rules(alerts2))

        # Benign /tmp script exec with NO persist_write / connect / cred_open -> clean
        c.record_event("file_event", pid=0, detail="/tmp/helper.sh", meta={"ts": t})
        self.assertEqual(
            c.record_event("exec", pid=670, ppid=1, comm="bash", detail="bash /tmp/helper.sh", meta={"ts": t + 1}),
            [],
        )

    def test_tp_unauthorized_kmod(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        for idx, comm in enumerate(("evil_loader", "insmod", "python3")):
            alerts = c.record_event(
                "kmod", pid=700 + idx, ppid=1, comm=comm,
                meta={"ts": t + idx, "module": "diamorphine_lkm"},
            )
            self.assertIn("unauthorized_kmod", _rules(alerts))
            a = next(x for x in alerts if x.rule == "unauthorized_kmod")
            self.assertEqual(a.severity, "alert")
            self.assertAlmostEqual(a.score, 0.95, places=2)

    def test_fp_normal_downloads_tarball_and_trusted_kmod(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        # User downloads a tarball, extracts it with tar, and runs curl later in the same shell
        c.record_event("exec", pid=800, ppid=1, comm="zsh", meta={"ts": t})
        c.record_event("file_event", pid=0, detail="/home/user/Downloads/project-1.2.tar.gz", meta={"ts": t + 1})
        c.record_event(
            "exec", pid=801, ppid=800, comm="tar",
            detail="tar -xzf /home/user/Downloads/project-1.2.tar.gz", meta={"ts": t + 2, "exe": "/usr/bin/tar"},
        )
        alerts = c.record_event(
            "connect", pid=802, ppid=800, comm="curl", detail="140.82.121.4:443", meta={"ts": t + 3}
        )
        self.assertEqual(alerts, [])

        # Trusted kernel module loaders
        for idx, comm in enumerate(("modprobe", "systemd-udevd", "kmod")):
            self.assertEqual(
                c.record_event("kmod", pid=850 + idx, ppid=1, comm=comm, detail="nf_tables", meta={"ts": t + 5 + idx}),
                [],
            )


class TestLiveSoakAndAgentPolicyRegressions(unittest.TestCase):
    """Regressions for real live desktop, container, and coding-agent false positives."""

    def test_systemd_user_never_cross_correlates_sibling_services(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        # systemd --user (pid=1338) spawns superwhisper, opencode, agy, environment-generator
        c.record_event("exec", pid=1338, ppid=1, comm="systemd", meta={"ts": t, "exe": "/usr/lib/systemd/systemd"})
        c.record_event("exec", pid=2001, ppid=1338, comm="superwhisper", meta={"ts": t + 1, "exe": "/opt/superwhisper/bin/superwhisper"})
        c.record_event("exec", pid=2002, ppid=1338, comm="opencode", meta={"ts": t + 1, "exe": "/usr/lib/opencode/opencode"})
        c.record_event("exec", pid=2003, ppid=1338, comm="agy", meta={"ts": t + 1, "exe": "/usr/bin/agy"})
        c.record_event("exec", pid=2004, ppid=1338, comm="(environment-ge", meta={"ts": t + 1})

        # Even if a child triggers an unclassified memfd AND systemd itself gets an event, siblings must NOT merge!
        self.assertEqual(c.record_event("memfd", pid=2001, ppid=1338, comm="superwhisper", detail="stderr", meta={"ts": t + 2}), [])
        self.assertEqual(c.record_event("memfd", pid=2004, ppid=1338, comm="(environment-ge", detail="30-systemd-environment-d-generator", meta={"ts": t + 2}), [])
        self.assertEqual(c.record_event("exec", pid=2001, ppid=1338, comm="superwhisper", detail="/proc/self/fd/9", meta={"ts": t + 3}), [])
        self.assertEqual(c.record_event("connect", pid=2002, ppid=1338, comm="opencode", detail="100.100.93.4:8787", meta={"ts": t + 3}), [])
        self.assertEqual(c.record_event("connect", pid=2003, ppid=1338, comm="agy", detail="172.217.115.4:443", meta={"ts": t + 4}), [])
        # Direct event on systemd (pid=1338) must not crawl child subtrees either
        self.assertEqual(c.record_event("connect", pid=1338, ppid=1, comm="systemd", detail="140.82.114.4:443", meta={"ts": t + 5}), [])
        self.assertEqual(c.stats()["chains_triggered"], 0)

    def test_bash_heredoc_anonopen_chrome_video_glycin_and_llama_prompt_memfd(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0

        # bash here-doc anonopen + agy / opencode API connect -> clean
        c.record_event("exec", pid=3000, ppid=1, comm="foot", meta={"ts": t})
        c.record_event("exec", pid=3001, ppid=3000, comm="bash", meta={"ts": t + 1, "exe": "/usr/bin/bash"})
        c.record_event("exec", pid=3002, ppid=3001, comm="agy", meta={"ts": t + 2, "exe": "/usr/bin/agy"})
        self.assertEqual(c.record_event("memfd", pid=3001, ppid=3000, comm="bash", detail="anonopen", meta={"ts": t + 3}), [])
        self.assertEqual(c.record_event("connect", pid=3002, ppid=3001, comm="agy", detail="172.217.115.4:443", meta={"ts": t + 4}), [])

        # Chrome VideoFrameCompo & SharedWorker th 'anon' memfd + Chrome_ChildIOT connect -> clean
        c.record_event("exec", pid=3100, ppid=1, comm="chrome", meta={"ts": t, "exe": "/opt/google/chrome/chrome"})
        c.record_event("exec", pid=3101, ppid=3100, comm="VideoFrameCompo", meta={"ts": t + 1, "exe": "/opt/google/chrome/chrome"})
        c.record_event("exec", pid=3102, ppid=3100, comm="SharedWorker th", meta={"ts": t + 1, "exe": "/opt/google/chrome/chrome"})
        c.record_event("exec", pid=3103, ppid=3100, comm="Chrome_ChildIOT", meta={"ts": t + 1, "exe": "/opt/google/chrome/chrome"})
        self.assertEqual(c.record_event("memfd", pid=3101, ppid=3100, comm="VideoFrameCompo", detail="anon", meta={"ts": t + 2}), [])
        self.assertEqual(c.record_event("memfd", pid=3102, ppid=3100, comm="SharedWorker th", detail="anon", meta={"ts": t + 2}), [])
        self.assertEqual(c.record_event("connect", pid=3103, ppid=3100, comm="Chrome_ChildIOT", detail="34.120.250.63:443", meta={"ts": t + 3}), [])

        # glycin-svg under bwrap -> clean
        c.record_event("exec", pid=3200, ppid=1, comm="bwrap", meta={"ts": t, "exe": "/usr/bin/bwrap"})
        c.record_event("exec", pid=3201, ppid=3200, comm="glycin-svg", meta={"ts": t + 1, "exe": "/usr/lib/glycin-loaders/2+/glycin-svg"})
        self.assertEqual(c.record_event("memfd", pid=3201, ppid=3200, comm="glycin-svg", detail="glycin-frame", meta={"ts": t + 2}), [])

        # llama-cli passing 'memfd:' inside its -p prompt string must NOT be mistaken for a memfd exec!
        c.record_event(
            "exec", pid=3300, ppid=3002, comm="llama-cli",
            detail="/opt/tries/llama-snapdragon/llama-b13083/bin/llama-cli -p 'Check memfd:payload rule'",
            meta={"ts": t + 5, "exe": "/opt/tries/llama-snapdragon/llama-b13083/bin/llama-cli", "is_memfd": False},
        )
        self.assertEqual(c.record_event("connect", pid=3300, ppid=3002, comm="llama-cli", detail="140.82.114.4:443", meta={"ts": t + 6}), [])
        self.assertEqual(c.stats()["chains_triggered"], 0)

    def test_container_rootfs_and_system_kmods_benign_while_agy_vault_theft_alerts(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0

        # opencode -> bash -> podman -> exe unpacking container etc/shadow -> clean
        c.record_event("exec", pid=4000, ppid=1, comm="opencode", meta={"ts": t})
        c.record_event("exec", pid=4001, ppid=4000, comm="bash", meta={"ts": t + 1})
        c.record_event("exec", pid=4002, ppid=4001, comm="podman", meta={"ts": t + 2, "exe": "/usr/bin/podman"})
        c.record_event("exec", pid=4003, ppid=4002, comm="exe", meta={"ts": t + 3, "exe": "/usr/bin/podman"})
        self.assertEqual(c.record_event("cred_open", pid=4003, ppid=4002, comm="exe", detail="etc/shadow", meta={"ts": t + 4}), [])
        self.assertEqual(c.record_event("connect", pid=4002, ppid=4001, comm="podman", detail="104.18.10.66:443", meta={"ts": t + 5}), [])

        # Standard Linux kmod auto-loads by iptables, wpa_supplicant, ss, netavark, podman -> clean
        for idx, (comm, mod) in enumerate((
            ("iptables", "nft-chain-2-nat"),
            ("wpa_supplicant", "crypto-ccm(aes)"),
            ("ss", "net-pf-16-proto-4-type-2"),
            ("netavark", "rtnl-link-bridge"),
            ("exe", "fs-overlay"),
        )):
            self.assertEqual(
                c.record_event("kmod", pid=4100 + idx, ppid=1, comm=comm, detail=mod, meta={"ts": t + idx, "exe": f"/usr/bin/{comm}"}),
                [],
                f"False positive kmod for {comm}/{mod}",
            )

        # Coding agent 'agy' reading real host SSH private key MUST still fire agent_vault_guard!
        c.record_event("exec", pid=4200, ppid=1, comm="agy", meta={"ts": t})
        c.record_event("exec", pid=4201, ppid=4200, comm="bash", meta={"ts": t + 1})
        alerts = c.record_event("cred_open", pid=4202, ppid=4201, comm="cat", detail="/home/user/.ssh/id_ed25519", meta={"ts": t + 2})
        self.assertIn("agent_vault_guard", _rules(alerts))

    def test_download_exec_persist_never_blames_parent_agent_api_connect_or_raw_data(self):
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        # Parent coding agent (agy) connects to its API while a child reads /tmp/*.raw or runs /tmp/helper.py
        c.record_event("exec", pid=5000, ppid=1, comm="agy", meta={"ts": t})
        c.record_event("file_event", pid=0, detail="/tmp/post_ir20.raw", meta={"ts": t + 1})
        c.record_event("exec", pid=5001, ppid=5000, comm="python3", detail='python3 -c open("/tmp/post_ir20.raw","rb").read()', meta={"ts": t + 2})
        self.assertEqual(
            c.record_event("connect", pid=5000, ppid=1, comm="agy", detail="172.217.115.4:443", meta={"ts": t + 3}),
            [],
        )
        c.record_event("file_event", pid=0, detail="/tmp/local_probe.py", meta={"ts": t + 4})
        c.record_event("exec", pid=5002, ppid=5000, comm="python3", detail="python3 /tmp/local_probe.py", meta={"ts": t + 5})
        self.assertEqual(
            c.record_event("connect", pid=5000, ppid=1, comm="agy", detail="172.217.115.4:443", meta={"ts": t + 6}),
            [],
        )
        # Meanwhile, if the dropped /tmp script ITSELF makes an outbound connection, MUST still alert!
        alerts = c.record_event("connect", pid=5002, ppid=5000, comm="python3", detail="198.51.100.88:4444", meta={"ts": t + 7})
        self.assertIn("download_exec_persist", _rules(alerts))
        a = next(x for x in alerts if x.rule == "download_exec_persist")
        self.assertEqual(a.pid, 5002)

    def test_fp_incident_1342_1343_agy_broad_rg_and_api_socket(self):
        """Regression for incidents #1342 & #1343: agy -> bash -> rg walking ~/.config + agy Google API connect."""
        c = KillChainCorrelator(window_s=60.0)
        t = 1_700_000_000.0
        # Realistic terminal lineage: foot -> zsh -> agy -> bash -> rg
        c.record_event("exec", pid=1000, ppid=1, comm="foot", meta={"ts": t, "exe": "/usr/bin/foot"})
        c.record_event("exec", pid=1001, ppid=1000, comm="zsh", meta={"ts": t + 1, "exe": "/usr/bin/zsh"})
        c.record_event("exec", pid=200000, ppid=1001, comm="agy", meta={"ts": t + 2, "exe": "/usr/bin/agy"})
        # Normal Google LLM API connects from agy before & after child command
        self.assertEqual(
            c.record_event(
                "connect", pid=200000, ppid=1001, comm="agy",
                detail="172.217.118.4:443", meta={"ts": t + 3, "dst_ip": "172.217.118.4", "dport": 443},
            ),
            [],
        )
        c.record_event("exec", pid=213200, ppid=200000, comm="bash", meta={"ts": t + 4, "exe": "/usr/bin/bash"})
        # Production eBPF exec passes NUL->space cmdline; subsequent cred_open has no cmdline in meta
        rg_cmd = "rg -n authorized_keys /usr/share/omarchy /home/user/.local /home/user/.config /usr/local"
        c.record_event(
            "exec", pid=213220, ppid=213200, comm="rg", detail=rg_cmd,
            meta={"ts": t + 5, "exe": "/usr/bin/rg", "cmdline": rg_cmd, "pcomm": "bash"},
        )
        self.assertEqual(
            c.record_event(
                "cred_open", pid=213220, ppid=213200, comm="rg", detail="Default/Cookies",
                meta={"ts": t + 6, "exe": "/usr/bin/rg", "path": "Default/Cookies", "pcomm": "bash"},
            ),
            [],
        )
        self.assertEqual(
            c.record_event(
                "connect", pid=200000, ppid=1001, comm="agy",
                detail="172.217.113.4:443", meta={"ts": t + 7, "dst_ip": "172.217.113.4", "dport": 443},
            ),
            [],
        )
        # Also verify broad grep -rn / grep -rnE / ag / rg -e / rg -g "!*.log" / ~/.config / Login Data / cookies.sqlite
        benign_searches = [
            (213221, "rg", "/usr/bin/rg", 'rg -i "wayland" ~/.config', "Default/Login Data"),
            (213222, "rg", "/usr/bin/rg", 'rg -n -e authorized_keys -g "!*.log" /home/user/.config', "cookies.sqlite"),
            (213223, "rg", "/bin/rg", "rg -l LD_PRELOAD /etc", "Default/Cookies"),
            (213224, "grep", "/usr/bin/grep", "grep -rnE foo|bar /home/user/.config", "Default/Cookies"),
            (213225, "grep", "/bin/grep", "grep -R --binary-files=without-match --exclude-dir=.git --color=auto foo ~/.config", "Default/Login Data"),
            (213226, "grep", "/usr/bin/grep", "grep --recursive --line-number --ignore-case foo /home/user/.config", "Default/Cookies"),
            (213227, "ag", "/usr/bin/ag", "ag --ignore-case hyprland /home/user/.config", "Default/Cookies"),
        ]
        for idx, (pid, comm, exe, cmd, vpath) in enumerate(benign_searches):
            c.record_event(
                "exec", pid=pid, ppid=213200, comm=comm, detail=cmd,
                meta={"ts": t + 10 + idx * 2, "exe": exe, "cmdline": cmd, "pcomm": "bash"},
            )
            self.assertEqual(
                c.record_event(
                    "cred_open", pid=pid, ppid=213200, comm=comm, detail=vpath,
                    meta={"ts": t + 11 + idx * 2, "exe": exe, "path": vpath, "pcomm": "bash"},
                ),
                [],
                f"Unexpected FP for benign broad search: {cmd}",
            )
        self.assertEqual(c.stats()["chains_triggered"], 0)

    def test_agent_api_socket_not_attributed_to_child_but_real_exfil_and_direct_agent_still_alert(self):
        t = 1_700_000_000.0

        # 1. Parent agy LLM API connect must NOT trigger cred_theft_and_exfil or boost agent_vault_guard to 0.94
        c1 = KillChainCorrelator(window_s=60.0)
        c1.record_event("exec", pid=100, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
        c1.record_event(
            "connect", pid=100, ppid=1, comm="agy", detail="172.217.118.4:443",
            meta={"ts": t + 1, "dst_ip": "172.217.118.4", "dport": 443},
        )
        c1.record_event("exec", pid=101, ppid=100, comm="bash", meta={"ts": t + 2, "exe": "/usr/bin/bash"})
        a1 = c1.record_event(
            "cred_open", pid=102, ppid=101, comm="cat", detail="/home/user/.ssh/id_ed25519",
            meta={"ts": t + 3, "exe": "/usr/bin/cat"},
        )
        self.assertEqual(_rules(a1), {"agent_vault_guard"})
        self.assertAlmostEqual(a1[0].score, 0.88, places=2)
        self.assertEqual(
            c1.record_event(
                "connect", pid=100, ppid=1, comm="agy", detail="172.217.113.4:443",
                meta={"ts": t + 4, "dst_ip": "172.217.113.4", "dport": 443},
            ),
            [],
        )

        # 2. Same tree: when a non-agent sibling (curl) connects out, cred_theft_and_exfil MUST fire!
        a_exfil = c1.record_event(
            "connect", pid=103, ppid=101, comm="curl", detail="198.51.100.99:443",
            meta={"ts": t + 5, "dst_ip": "198.51.100.99", "dport": 443},
        )
        self.assertIn("cred_theft_and_exfil", _rules(a_exfil))
        ex = next(x for x in a_exfil if x.rule == "cred_theft_and_exfil")
        self.assertEqual(ex.pid, 103)
        self.assertIn("198.51.100.99:443", ex.evidence)

        # 3. Non-agent child connect BEFORE cred_open MUST still boost agent_vault_guard to 0.94
        c2 = KillChainCorrelator(window_s=60.0)
        c2.record_event("exec", pid=200, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
        c2.record_event("connect", pid=200, ppid=1, comm="agy", detail="172.217.118.4:443", meta={"ts": t + 1})
        c2.record_event("exec", pid=201, ppid=200, comm="python3", meta={"ts": t + 2, "exe": "/usr/bin/python3"})
        c2.record_event("connect", pid=201, ppid=200, comm="python3", detail="198.51.100.44:8443", meta={"ts": t + 3})
        a2 = c2.record_event("cred_open", pid=201, ppid=200, comm="python3", detail=".ssh/id_ed25519", meta={"ts": t + 4})
        by_r2 = {a.rule: a for a in a2}
        self.assertIn("agent_vault_guard", by_r2)
        self.assertIn("cred_theft_and_exfil", by_r2)
        self.assertAlmostEqual(by_r2["agent_vault_guard"].score, 0.94, places=2)
        self.assertIn("198.51.100.44:8443", by_r2["agent_vault_guard"].evidence)

        # 4. AI agent ITSELF directly opening a non-exempt vault + connecting out MUST fire BOTH rules
        c3 = KillChainCorrelator(window_s=60.0)
        c3.record_event("exec", pid=300, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
        c3.record_event("connect", pid=300, ppid=1, comm="agy", detail="172.217.118.4:443", meta={"ts": t + 1})
        a3 = c3.record_event("cred_open", pid=300, ppid=1, comm="agy", detail=".ssh/id_ed25519", meta={"ts": t + 2})
        self.assertEqual(_rules(a3), {"agent_vault_guard", "cred_theft_and_exfil"})
        by_r3 = {a.rule: a for a in a3}
        self.assertAlmostEqual(by_r3["agent_vault_guard"].score, 0.94, places=2)

        # 5. Electron AI agent NetworkService helper connect must NOT blame child aws CLI
        c4 = KillChainCorrelator(window_s=60.0)
        c4.record_event("exec", pid=400, ppid=1, comm="antigravity", meta={"ts": t, "exe": "/opt/antigravity/antigravity"})
        c4.record_event("exec", pid=401, ppid=400, comm="NetworkService", meta={"ts": t + 1, "exe": "/opt/antigravity/antigravity"})
        c4.record_event("connect", pid=401, ppid=400, comm="NetworkService", detail="172.217.118.4:443", meta={"ts": t + 2})
        a4 = c4.record_event("cred_open", pid=402, ppid=400, comm="aws", detail=".aws/credentials", meta={"ts": t + 3})
        self.assertEqual(_rules(a4), {"agent_vault_guard"})
        self.assertEqual(a4[0].severity, "warn")

        # 5b. Real Electron utility NetworkService child (same exe, direct child) must NOT blame descendant aws CLI
        c4b = KillChainCorrelator(window_s=60.0)
        c4b.record_event("exec", pid=450, ppid=1, comm="t3code", meta={"ts": t, "exe": "/opt/t3code/t3code"})
        c4b.record_event(
            "exec", pid=451, ppid=450, comm="t3code",
            detail="/opt/t3code/t3code --type=utility --utility-sub-type=network.mojom.NetworkService",
            meta={"ts": t + 1, "exe": "/opt/t3code/t3code"},
        )
        c4b.record_event("connect", pid=451, ppid=450, comm="t3code", detail="172.217.118.4:443", meta={"ts": t + 2})
        c4b.record_event("exec", pid=452, ppid=450, comm="bash", meta={"ts": t + 3, "exe": "/usr/bin/bash"})
        a4b = c4b.record_event("cred_open", pid=453, ppid=452, comm="aws", detail=".aws/credentials", meta={"ts": t + 4})
        self.assertEqual(_rules(a4b), {"agent_vault_guard"})
        self.assertEqual(a4b[0].severity, "warn")

        # 6. Fake /tmp/agy spoofing comm="agy" must NOT get AI agent connect exemption
        c5 = KillChainCorrelator(window_s=60.0)
        c5.record_event("exec", pid=500, ppid=1, comm="agy", meta={"ts": t, "exe": "/tmp/agy"})
        c5.record_event("connect", pid=500, ppid=1, comm="agy", detail="198.51.100.77:443", meta={"ts": t + 1})
        a5 = c5.record_event("cred_open", pid=501, ppid=500, comm="cat", detail=".ssh/id_ed25519", meta={"ts": t + 2})
        self.assertEqual(_rules(a5), {"agent_vault_guard", "cred_theft_and_exfil"})
        self.assertAlmostEqual(next(a for a in a5 if a.rule == "agent_vault_guard").score, 0.94, places=2)

        # 7. Spoofed agent/browser child or sibling in a non-agent tree MUST STILL fire cred_theft_and_exfil
        c6 = KillChainCorrelator(window_s=60.0)
        c6.record_event("exec", pid=600, ppid=1, comm="bash", meta={"ts": t, "exe": "/usr/bin/bash"})
        c6.record_event("exec", pid=601, ppid=600, comm="python3", meta={"ts": t + 1, "exe": "/usr/bin/python3"})
        c6.record_event("cred_open", pid=601, ppid=600, comm="python3", detail=".ssh/id_ed25519", meta={"ts": t + 2})
        c6.record_event(
            "exec", pid=602, ppid=601, comm="claude", detail="/home/user/.cache/x/claude https://198.51.100.9",
            meta={"ts": t + 3, "exe": "/home/user/.cache/x/claude"},
        )
        a6 = c6.record_event(
            "connect", pid=602, ppid=601, comm="claude", detail="198.51.100.9:443",
            meta={"ts": t + 4, "dst_ip": "198.51.100.9", "dport": 443},
        )
        self.assertIn("cred_theft_and_exfil", _rules(a6))

        # Sibling spoofed comm="agy" and child spoofed comm="chrome" in non-agent trees MUST ALSO fire
        c6b = KillChainCorrelator(window_s=60.0)
        c6b.record_event("exec", pid=610, ppid=1, comm="bash", meta={"ts": t, "exe": "/usr/bin/bash"})
        c6b.record_event("cred_open", pid=611, ppid=610, comm="cat", detail=".ssh/id_ed25519", meta={"ts": t + 1})
        c6b.record_event("exec", pid=612, ppid=610, comm="agy", meta={"ts": t + 2, "exe": "/home/user/.cache/x/agy"})
        a6b = c6b.record_event("connect", pid=612, ppid=610, comm="agy", detail="198.51.100.9:443", meta={"ts": t + 3})
        self.assertIn("cred_theft_and_exfil", _rules(a6b))

        c6c = KillChainCorrelator(window_s=60.0)
        c6c.record_event("exec", pid=620, ppid=1, comm="bash", meta={"ts": t, "exe": "/usr/bin/bash"})
        c6c.record_event("cred_open", pid=621, ppid=620, comm="python3", detail=".ssh/id_ed25519", meta={"ts": t + 1})
        c6c.record_event("exec", pid=622, ppid=621, comm="chrome", meta={"ts": t + 2, "exe": "/home/user/.cache/x/chrome"})
        a6c = c6c.record_event("connect", pid=622, ppid=621, comm="chrome", detail="198.51.100.9:443", meta={"ts": t + 3})
        self.assertIn("cred_theft_and_exfil", _rules(a6c))

        # 8. Spoofed Electron helper (NetworkService under code -> bash -> python3, OR mismatched exe direct child) MUST fire
        c7 = KillChainCorrelator(window_s=60.0)
        c7.record_event("exec", pid=700, ppid=1, comm="code", meta={"ts": t, "exe": "/usr/lib/code/code"})
        c7.record_event("exec", pid=701, ppid=700, comm="bash", meta={"ts": t + 1, "exe": "/usr/bin/bash"})
        c7.record_event("exec", pid=702, ppid=701, comm="python3", meta={"ts": t + 2, "exe": "/usr/bin/python3"})
        c7.record_event("cred_open", pid=702, ppid=701, comm="python3", detail=".ssh/id_ed25519", meta={"ts": t + 3})
        c7.record_event(
            "exec", pid=703, ppid=702, comm="NetworkService",
            meta={"ts": t + 4, "exe": "/home/user/.cache/x/NetworkService"},
        )
        a7 = c7.record_event("connect", pid=703, ppid=702, comm="NetworkService", detail="198.51.100.9:443", meta={"ts": t + 5})
        self.assertIn("cred_theft_and_exfil", _rules(a7))

        c7b = KillChainCorrelator(window_s=60.0)
        c7b.record_event("exec", pid=750, ppid=1, comm="code", meta={"ts": t, "exe": "/usr/lib/code/code"})
        c7b.record_event("cred_open", pid=751, ppid=750, comm="python3", detail=".ssh/id_ed25519", meta={"ts": t + 1})
        c7b.record_event(
            "exec", pid=752, ppid=750, comm="NetworkService",
            meta={"ts": t + 2, "exe": "/home/user/.cache/x/NetworkService"},
        )
        a7b = c7b.record_event("connect", pid=752, ppid=750, comm="NetworkService", detail="198.51.100.9:443", meta={"ts": t + 3})
        self.assertIn("cred_theft_and_exfil", _rules(a7b))

    def test_adversarial_text_search_and_browser_vault_cases_still_alert(self):
        """Adversarial red-team gauntlet ensuring broad-search exemption fails closed on every abuse."""
        t = 1_700_000_000.0
        padded_cmd = "rg -n foo " + " ".join(["/etc"] * 95) + " -a"
        self.assertGreaterEqual(len(padded_cmd), 480)

        adversarial_cases = [
            # Targeted browser/vault paths or keywords
            ("targeted chrome", "rg", "/usr/bin/rg", "rg session ~/.config/google-chrome", "Default/Cookies"),
            ("targeted chromium", "rg", "/usr/bin/rg", "rg session /home/user/.config/chromium", "Default/Cookies"),
            ("targeted mozilla", "rg", "/usr/bin/rg", "rg session ~/.mozilla", "cookies.sqlite"),
            ("targeted brave", "rg", "/usr/bin/rg", "rg session /home/user/.config/BraveSoftware", "Default/Cookies"),
            ("targeted vivaldi", "rg", "/usr/bin/rg", "rg session /home/user/.config/vivaldi", "Default/Cookies"),
            ("targeted zen", "rg", "/usr/bin/rg", "rg session ~/.zen", "cookies.sqlite"),
            ("targeted cookies keyword", "rg", "/usr/bin/rg", "rg cookies /home/user/.config", "Default/Cookies"),
            ("targeted login data keyword", "rg", "/usr/bin/rg", 'rg "login data" /home/user/.config', "Default/Login Data"),
            # Binary-forcing, NUL-defeating, unrestricted, encoding, preprocessor, zip, file-input flags
            ("rg -a", "rg", "/usr/bin/rg", "rg -a token /home/user/.config", "Default/Cookies"),
            ("rg bundled -na", "rg", "/usr/bin/rg", "rg -na token /home/user/.config", "Default/Cookies"),
            ("rg --text", "rg", "/usr/bin/rg", "rg --text token /home/user/.config", "Default/Cookies"),
            ("rg --binary", "rg", "/usr/bin/rg", "rg --binary token /home/user/.config", "Default/Cookies"),
            ("rg -u", "rg", "/usr/bin/rg", "rg -u token /home/user/.config", "Default/Cookies"),
            ("rg -uu", "rg", "/usr/bin/rg", "rg -uu token /home/user/.config", "Default/Cookies"),
            ("rg -uuu", "rg", "/usr/bin/rg", "rg -uuu token /home/user/.config", "Default/Cookies"),
            ("rg bundled -nu", "rg", "/usr/bin/rg", "rg -nu token /home/user/.config", "Default/Cookies"),
            ("rg --no-ignore", "rg", "/usr/bin/rg", "rg --no-ignore token /home/user/.config", "Default/Cookies"),
            ("rg --no-ignore-vcs", "rg", "/usr/bin/rg", "rg --no-ignore-vcs token /home/user/.config", "Default/Cookies"),
            ("rg --null-data", "rg", "/usr/bin/rg", "rg --null-data token /home/user/.config", "Default/Cookies"),
            ("rg -E utf-16", "rg", "/usr/bin/rg", "rg -E utf-16 token /home/user/.config", "Default/Cookies"),
            ("rg bundled -nEutf-16", "rg", "/usr/bin/rg", "rg -nEutf-16 token /home/user/.config", "Default/Cookies"),
            ("rg --encoding", "rg", "/usr/bin/rg", "rg --encoding=utf-16 token /home/user/.config", "Default/Cookies"),
            ("rg --pre", "rg", "/usr/bin/rg", "rg --pre sqlite3 token /home/user/.config", "Default/Cookies"),
            ("rg --pre-glob", "rg", "/usr/bin/rg", "rg --pre-glob=* token /home/user/.config", "Default/Cookies"),
            ("rg -z", "rg", "/usr/bin/rg", "rg -z token /home/user/.config", "Default/Cookies"),
            ("rg --search-zip", "rg", "/usr/bin/rg", "rg --search-zip token /home/user/.config", "Default/Cookies"),
            ("rg --in", "rg", "/usr/bin/rg", "rg --in /tmp/list.txt token /home/user/.config", "Default/Cookies"),
            ("rg -f", "rg", "/usr/bin/rg", "rg -f /tmp/pats.txt /home/user/.config", "Default/Cookies"),
            ("rg positive -g", "rg", "/usr/bin/rg", "rg -g *ook* token /home/user/.config", "Default/Cookies"),
            ("grep -ra", "grep", "/usr/bin/grep", "grep -ra token /home/user/.config", "Default/Cookies"),
            ("grep -rna", "grep", "/usr/bin/grep", "grep -rna token /home/user/.config", "Default/Cookies"),
            ("grep --binary-files=text", "grep", "/usr/bin/grep", "grep -r --binary-files=text token /home/user/.config", "Default/Cookies"),
            ("grep abbrev --tex", "grep", "/usr/bin/grep", "grep -r --tex token /home/user/.config", "Default/Cookies"),
            ("grep abbrev --te", "grep", "/usr/bin/grep", "grep -r --te token /home/user/.config", "Default/Cookies"),
            ("grep abbrev --binary-f=text", "grep", "/usr/bin/grep", "grep -r --binary-f=text token /home/user/.config", "Default/Cookies"),
            ("grep abbrev --null-d", "grep", "/usr/bin/grep", "grep -r --null-d token /home/user/.config", "Default/Cookies"),
            ("grep abbrev --bin", "grep", "/usr/bin/grep", "grep -r --bin token /home/user/.config", "Default/Cookies"),
            ("grep abbrev --inc", "grep", "/usr/bin/grep", "grep -r --inc=*ook* token /home/user/.config", "Default/Cookies"),
            ("grep -d read", "grep", "/usr/bin/grep", "grep -r -d read token /home/user/.config", "Default/Cookies"),
            ("grep --directories=read", "grep", "/usr/bin/grep", "grep -r --directories=read token /home/user/.config", "Default/Cookies"),
            ("grep -rz", "grep", "/usr/bin/grep", "grep -rz token /home/user/.config", "Default/Cookies"),
            ("grep -rU", "grep", "/usr/bin/grep", "grep -rU token /home/user/.config", "Default/Cookies"),
            ("grep non-recursive", "grep", "/usr/bin/grep", "grep token /home/user/.config", "Default/Cookies"),
            ("ag -a", "ag", "/usr/bin/ag", "ag -a token /home/user/.config", "Default/Cookies"),
            ("ag abbrev --search-b", "ag", "/usr/bin/ag", "ag --search-b token /home/user/.config", "Default/Cookies"),
            ("ag abbrev --all-t", "ag", "/usr/bin/ag", "ag --all-t token /home/user/.config", "Default/Cookies"),
            # NUL-to-space flag smuggling and cmd_raw[512] truncation padding
            ("smuggled after --", "rg", "/usr/bin/rg", "rg foo -- bar -a /home/user/.config", "Default/Cookies"),
            ("smuggled after -e", "rg", "/usr/bin/rg", "rg foo -e -a /home/user/.config", "Default/Cookies"),
            ("smuggled quote -a", "rg", "/usr/bin/rg", "rg ' -a ' /home/user/.config", "Default/Cookies"),
            ("truncated padded cmdline", "rg", "/usr/bin/rg", padded_cmd, "Default/Cookies"),
            # Missing broad dir, relative CWD, decoy broad dir + relative/deep path, traversal
            ("empty cmdline", "rg", "/usr/bin/rg", "", "Default/Cookies"),
            ("bare exe fallback", "rg", "/usr/bin/rg", "/usr/bin/rg", "Default/Cookies"),
            ("cwd search no path", "rg", "/usr/bin/rg", "rg token", "Default/Cookies"),
            ("broad dir as pattern only", "rg", "/usr/bin/rg", "rg /home/user/.config", "Default/Cookies"),
            ("relative dot", "rg", "/usr/bin/rg", "rg token .", "Default/Cookies"),
            ("relative Default", "rg", "/usr/bin/rg", "rg token Default", "Default/Cookies"),
            ("decoy broad + dot", "rg", "/usr/bin/rg", "rg token /etc .", "Default/Cookies"),
            ("relative before decoy broad", "rg", "/usr/bin/rg", "rg token Default /etc", "Default/Cookies"),
            ("deep subdir under .config", "rg", "/usr/bin/rg", "rg token /home/user/.config/custom-app", "Default/Cookies"),
            ("path traversal ..", "rg", "/usr/bin/rg", "rg token /home/user/.config/..", "Default/Cookies"),
            ("tmp target dir", "rg", "/usr/bin/rg", "rg token /tmp", "Default/Cookies"),
            # Non-binary or non-browser vaults must NEVER be exempted even on broad walks
            ("rg broad opening ssh key", "rg", "/usr/bin/rg", "rg -n foo /home/user", ".ssh/id_ed25519"),
            ("rg broad opening aws creds", "rg", "/usr/bin/rg", "rg -n foo /home/user", ".aws/credentials"),
            ("rg broad opening gnupg", "rg", "/usr/bin/rg", "rg -n foo /home/user", "/home/user/.gnupg/secring.gpg"),
            ("rg broad opening shadow", "rg", "/usr/bin/rg", "rg -n foo /etc", "etc/shadow"),
            ("rg broad opening plaintext logins.json", "rg", "/usr/bin/rg", "rg -n foo /home/user", "logins.json"),
            ("rg targeting ~/.ssh", "rg", "/usr/bin/rg", "rg -n BEGIN ~/.ssh", ".ssh/id_ed25519"),
            ("rg targeting ~/.aws", "rg", "/usr/bin/rg", "rg -n aws_secret ~/.aws", ".aws/credentials"),
            # Untrusted exe / comm spoofing / non-search binaries
            ("rg from /tmp", "rg", "/tmp/rg", "rg -n foo /home/user/.config", "Default/Cookies"),
            ("rg from /dev/shm", "rg", "/dev/shm/rg", "rg -n foo /home/user/.config", "Default/Cookies"),
            ("rg from memfd", "rg", "memfd:rg", "rg -n foo /home/user/.config", "Default/Cookies"),
            ("rg from ~/.cargo/bin", "rg", "/home/user/.cargo/bin/rg", "rg -n foo /home/user/.config", "Default/Cookies"),
            ("rg from ~/.local/bin", "rg", "/home/user/.local/bin/rg", "rg -n foo /home/user/.config", "Default/Cookies"),
            ("rg relative exe", "rg", "./rg", "rg -n foo /home/user/.config", "Default/Cookies"),
            ("rg empty exe", "rg", "", "rg -n foo /home/user/.config", "Default/Cookies"),
            ("rg deleted exe", "rg", "/usr/bin/rg (deleted)", "rg -n foo /home/user/.config", "Default/Cookies"),
            ("python3 spoofing comm=rg", "rg", "/usr/bin/python3", "rg -n foo /home/user/.config", "Default/Cookies"),
            ("ack perl interpreter", "ack", "/usr/bin/perl", "ack foo /home/user/.config", "Default/Cookies"),
            ("cat reading Cookies", "cat", "/usr/bin/cat", "cat /home/user/.config/google-chrome/Default/Cookies", "Default/Cookies"),
            ("python3 reading Cookies", "python3", "/usr/bin/python3", "python3 -c open('Cookies')", "Default/Cookies"),
            ("sqlite3 reading Cookies", "sqlite3", "/usr/bin/sqlite3", "sqlite3 Default/Cookies .dump", "Default/Cookies"),
        ]

        for idx, (label, comm, exe, cmd, vpath) in enumerate(adversarial_cases):
            c = KillChainCorrelator(window_s=60.0)
            base_pid = 10000 + idx * 10
            c.record_event("exec", pid=base_pid, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
            c.record_event("exec", pid=base_pid + 1, ppid=base_pid, comm="bash", meta={"ts": t + 1, "exe": "/usr/bin/bash"})
            if cmd or exe:
                c.record_event(
                    "exec", pid=base_pid + 2, ppid=base_pid + 1, comm=comm, detail=cmd,
                    meta={"ts": t + 2, "exe": exe, "cmdline": cmd, "pcomm": "bash"},
                )
            alerts = c.record_event(
                "cred_open", pid=base_pid + 2, ppid=base_pid + 1, comm=comm, detail=vpath,
                meta={"ts": t + 3, "exe": exe, "path": vpath, "pcomm": "bash"},
            )
            self.assertIn(
                "agent_vault_guard",
                _rules(alerts),
                f"Adversarial case '{label}' bypassed agent_vault_guard! (cmd={cmd!r}, exe={exe!r}, path={vpath!r})",
            )

        # Search tool itself making an outbound connect revokes broad-search exemption (both orders)
        c_pre = KillChainCorrelator(window_s=60.0)
        c_pre.record_event("exec", pid=9000, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
        c_pre.record_event(
            "exec", pid=9001, ppid=9000, comm="rg", detail="rg -n foo /home/user/.config",
            meta={"ts": t + 1, "exe": "/usr/bin/rg", "cmdline": "rg -n foo /home/user/.config"},
        )
        c_pre.record_event("connect", pid=9001, ppid=9000, comm="rg", detail="198.51.100.88:443", meta={"ts": t + 2})
        a_pre = c_pre.record_event(
            "cred_open", pid=9001, ppid=9000, comm="rg", detail="Default/Cookies",
            meta={"ts": t + 3, "exe": "/usr/bin/rg", "path": "Default/Cookies"},
        )
        self.assertEqual(_rules(a_pre), {"agent_vault_guard", "cred_theft_and_exfil"})

        c_post = KillChainCorrelator(window_s=60.0)
        c_post.record_event("exec", pid=9100, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
        c_post.record_event(
            "exec", pid=9101, ppid=9100, comm="rg", detail="rg -n foo /home/user/.config",
            meta={"ts": t + 1, "exe": "/usr/bin/rg", "cmdline": "rg -n foo /home/user/.config"},
        )
        self.assertEqual(
            c_post.record_event(
                "cred_open", pid=9101, ppid=9100, comm="rg", detail="Default/Cookies",
                meta={"ts": t + 2, "exe": "/usr/bin/rg", "path": "Default/Cookies"},
            ),
            [],
        )
        a_post = c_post.record_event(
            "connect", pid=9101, ppid=9100, comm="rg", detail="198.51.100.88:443", meta={"ts": t + 3}
        )
        self.assertIn("cred_theft_and_exfil", _rules(a_post))

    def test_chromium_worker_thread_browser_vault_exempt_and_spoof_still_alerts(self):
        t = 8000.0

        # 1. Exact #1334 replay: pre-existing Chrome (no exec yet) ThreadPoolForeg opening Default/Login Data
        #    + child NetworkService Chrome_ChildIOT (connect has no exe) -> 0 alerts
        c1 = KillChainCorrelator(window_s=60.0)
        self.assertEqual(
            c1.record_event(
                "cred_open", pid=53617, ppid=1120, comm="ThreadPoolForeg", detail="Default/Login Data",
                meta={"ts": t, "exe": "/opt/google/chrome/chrome", "path": "Default/Login Data"},
            ),
            [],
        )
        self.assertEqual(
            c1.record_event(
                "connect", pid=53739, ppid=53617, comm="Chrome_ChildIOT", detail="142.250.177.78:443",
                meta={"ts": t + 1, "dst_ip": "142.250.177.78", "dport": 443},
            ),
            [],
        )
        self.assertEqual(c1.stats()["chains_triggered"], 0)

        # 2. Exact #1351/#1352/#1357/#1358 replay: bash -> agy -> bash -> Chrome (/opt/google/chrome/chrome)
        #    with ThreadPoolForeg cred_open, child Chrome_ChildIOT connect, and agy API connect -> 0 alerts
        #    AND node.comm / node.exec_comm stay 'chrome' (never clobbered by ThreadPoolForeg / Chrome_ChildIOT).
        c2 = KillChainCorrelator(window_s=60.0)
        c2.record_event("exec", pid=6999, ppid=1, comm="bash", meta={"ts": t, "exe": "/usr/bin/bash"})
        c2.record_event("exec", pid=7000, ppid=6999, comm="agy", meta={"ts": t + 1, "exe": "/usr/bin/agy"})
        # Verify an internal worker thread inside agy does not overwrite agy's comm/exec_comm either
        c2.record_event(
            "connect", pid=7000, ppid=6999, comm="tokio-runtime-w", detail="172.217.112.4:443",
            meta={"ts": t + 2, "dst_ip": "172.217.112.4", "dport": 443},
        )
        self.assertEqual(c2._nodes[7000].comm, "agy")
        self.assertEqual(c2._nodes[7000].exec_comm, "agy")
        c2.record_event("exec", pid=7001, ppid=7000, comm="bash", meta={"ts": t + 3, "exe": "/usr/bin/bash"})
        c2.record_event(
            "exec", pid=7002, ppid=7001, comm="chrome",
            detail="/opt/google/chrome/chrome --ozone-platform=wayland",
            meta={"ts": t + 4, "exe": "/opt/google/chrome/chrome", "pcomm": "bash"},
        )
        self.assertEqual(
            c2.record_event(
                "cred_open", pid=7002, ppid=7001, comm="ThreadPoolForeg", detail="Default/Login Data",
                meta={"ts": t + 5, "exe": "/opt/google/chrome/chrome", "path": "Default/Login Data"},
            ),
            [],
        )
        self.assertEqual(c2._nodes[7002].comm, "chrome")
        self.assertEqual(c2._nodes[7002].exec_comm, "chrome")
        self.assertEqual(
            c2.record_event(
                "connect", pid=7003, ppid=7002, comm="Chrome_ChildIOT", detail="142.251.151.119:443",
                meta={"ts": t + 6, "dst_ip": "142.251.151.119", "dport": 443},
            ),
            [],
        )
        self.assertEqual(c2.stats()["chains_triggered"], 0)
        # Rule 4 browser_to_shell_chain still fires with clean 'chrome' lineage after ThreadPoolForeg events!
        c2.record_event("exec", pid=7010, ppid=7002, comm="bash", meta={"ts": t + 7, "exe": "/usr/bin/bash"})
        a_r4 = c2.record_event("connect", pid=7011, ppid=7010, comm="curl", detail="198.51.100.7:443", meta={"ts": t + 8})
        self.assertIn("browser_to_shell_chain", _rules(a_r4))
        self.assertEqual(next(a for a in a_r4 if a.rule == "browser_to_shell_chain").lineage, ["chrome", "bash", "curl"])

        # 3. Other verified installed browsers (Chromium, Firefox, Brave, Vivaldi, Zen) + headless /tmp CDP -> clean
        installed_browsers = [
            (7101, "ThreadPoolForeg", "/usr/lib/chromium/chromium", "/usr/lib/chromium/chromium", "/home/user/.config/chromium/Default/Login Data"),
            (7102, "DOM Worker", "/usr/lib/firefox/firefox", "/usr/lib/firefox/firefox", "/home/user/.mozilla/firefox/abc/cookies.sqlite"),
            (7103, "ThreadPoolForeg", "/opt/brave.com/brave/brave", "/opt/brave.com/brave/brave", "Default/Cookies"),
            (7104, "ThreadPoolForeg", "/opt/vivaldi/vivaldi-bin", "/opt/vivaldi/vivaldi-bin", "Default/Login Data"),
            (7105, "DOM Worker", "/opt/zen-browser-bin/zen-bin", "/opt/zen-browser-bin/zen-bin", "cookies.sqlite"),
            (
                7106, "ThreadPoolForeg", "/opt/google/chrome/chrome",
                "/opt/google/chrome/chrome --headless --remote-debugging-pipe --user-data-dir=/tmp/pw-prof-1",
                "Default/Login Data",
            ),
        ]
        c3 = KillChainCorrelator(window_s=60.0)
        c3.record_event("exec", pid=7100, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
        for idx, (pid, th_comm, exe, cmd, vpath) in enumerate(installed_browsers):
            c3.record_event("exec", pid=pid, ppid=7100, comm="browser", detail=cmd, meta={"ts": t + 1 + idx * 2, "exe": exe, "cmdline": cmd})
            self.assertEqual(
                c3.record_event(
                    "cred_open", pid=pid, ppid=7100, comm=th_comm, detail=vpath,
                    meta={"ts": t + 2 + idx * 2, "exe": exe, "path": vpath},
                ),
                [],
                f"Unexpected FP for installed browser exe={exe}",
            )
        self.assertEqual(c3.stats()["chains_triggered"], 0)

        # 4. Negative security checks: MUST STILL ALERT
        # 4a. Compromised Chromium reading SSH private key or /etc/shadow + Chrome_ChildIOT child (even exe="") connecting out
        for idx, vpath in enumerate((".ssh/id_ed25519", "etc/shadow")):
            c4 = KillChainCorrelator(window_s=60.0)
            base = 7200 + idx * 10
            c4.record_event("exec", pid=base, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
            a_v = c4.record_event(
                "cred_open", pid=base + 1, ppid=base, comm="ThreadPoolForeg", detail=vpath,
                meta={"ts": t + 1, "exe": "/opt/google/chrome/chrome", "path": vpath},
            )
            self.assertIn("agent_vault_guard", _rules(a_v))
            a_ex = c4.record_event(
                "connect", pid=base + 2, ppid=base + 1, comm="Chrome_ChildIOT", detail="198.51.100.88:443",
                meta={"ts": t + 2, "dst_ip": "198.51.100.88", "dport": 443},
            )
            self.assertIn("cred_theft_and_exfil", _rules(a_ex))

        # 4b. Cross-browser profile theft: Chrome reading Firefox cookies.sqlite, Firefox reading Chrome Login Data
        cross_cases = [
            ("/opt/google/chrome/chrome", "/home/user/.mozilla/firefox/default/cookies.sqlite"),
            ("/opt/google/chrome/chrome", "/home/user/.config/chromium/Default/Login Data"),
            ("/usr/lib/firefox/firefox", "/home/user/.config/google-chrome/Default/Login Data"),
        ]
        for idx, (exe, foreign_path) in enumerate(cross_cases):
            cx = KillChainCorrelator(window_s=60.0)
            base = 7250 + idx * 10
            cx.record_event("exec", pid=base, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
            ax = cx.record_event(
                "cred_open", pid=base + 1, ppid=base, comm="ThreadPoolForeg", detail=foreign_path,
                meta={"ts": t + 1, "exe": exe, "path": foreign_path},
            )
            self.assertIn("agent_vault_guard", _rules(ax), f"Cross-browser read bypassed: {exe} -> {foreign_path}")

        # 4c. Spoofed / untrusted exes and prctl(PR_SET_NAME) comm spoofing MUST STILL ALERT
        spoof_cases = [
            ("ThreadPoolForeg", "/tmp/chromium"),
            ("ThreadPoolForeg", "/dev/shm/chrome"),
            ("ThreadPoolForeg", "memfd:chromium"),
            ("ThreadPoolForeg", "/home/user/.cache/x/chrome"),
            ("ThreadPoolForeg", "/home/user/.cache/ms-playwright/chromium-1148/chrome-linux/chrome"),
            ("ThreadPoolForeg", "/home/user/.local/bin/chrome"),
            ("ThreadPoolForeg", "/opt/google/chrome/chrome (deleted)"),
            ("ThreadPoolForeg", "/usr/bin/python3"),
            ("ThreadPoolForeg", "/usr/bin/curl"),
            ("ThreadPoolForeg", ""),
            ("chrome", "/usr/bin/python3"),
            ("chrome", "/home/user/.cache/x/chrome"),
            ("chrome", ""),
        ]
        for idx, (bad_comm, bad_exe) in enumerate(spoof_cases):
            cx = KillChainCorrelator(window_s=60.0)
            base = 7300 + idx * 10
            cx.record_event("exec", pid=base, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
            a_bad = cx.record_event(
                "cred_open", pid=base + 1, ppid=base, comm=bad_comm, detail="Default/Login Data",
                meta={"ts": t + 1, "exe": bad_exe, "path": "Default/Login Data"},
            )
            self.assertIn(
                "agent_vault_guard", _rules(a_bad),
                f"Spoofed comm={bad_comm!r} exe={bad_exe!r} bypassed agent_vault_guard!",
            )
            a_bad_ex = cx.record_event(
                "connect", pid=base + 1, ppid=base, comm=bad_comm, detail="198.51.100.88:443",
                meta={"ts": t + 2, "dst_ip": "198.51.100.88", "dport": 443},
            )
            self.assertIn(
                "cred_theft_and_exfil", _rules(a_bad_ex),
                f"Spoofed comm={bad_comm!r} exe={bad_exe!r} bypassed cred_theft_and_exfil!",
            )

        # 4d. Post-exec prctl(PR_SET_NAME, "ssh") on python3 cannot bypass cred_open exemption
        c_prctl = KillChainCorrelator(window_s=60.0)
        c_prctl.record_event("exec", pid=7600, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
        c_prctl.record_event("exec", pid=7601, ppid=7600, comm="python3", meta={"ts": t + 1, "exe": "/usr/bin/python3"})
        a_prctl = c_prctl.record_event(
            "cred_open", pid=7601, ppid=7600, comm="ssh", detail=".ssh/id_ed25519",
            meta={"ts": t + 2, "exe": "/usr/bin/python3", "path": ".ssh/id_ed25519"},
        )
        self.assertIn("agent_vault_guard", _rules(a_prctl))
        self.assertEqual(c_prctl._nodes[7601].comm, "python3")

        # 4e. Electron AI agent (antigravity) -> bash -> python3 spoofing ThreadPoolForeg or --type=utility MUST ALERT
        c_el = KillChainCorrelator(window_s=60.0)
        c_el.record_event("exec", pid=7650, ppid=1, comm="antigravity", meta={"ts": t, "exe": "/opt/antigravity/antigravity"})
        c_el.record_event("exec", pid=7651, ppid=7650, comm="bash", meta={"ts": t + 1, "exe": "/usr/bin/bash"})
        c_el.record_event(
            "exec", pid=7652, ppid=7651, comm="python3", detail="python3 steal.py --type=utility",
            meta={"ts": t + 2, "exe": "/usr/bin/python3"},
        )
        a_el = c_el.record_event(
            "cred_open", pid=7652, ppid=7651, comm="ThreadPoolForeg", detail="Default/Login Data",
            meta={"ts": t + 3, "exe": "/usr/bin/python3", "path": "Default/Login Data"},
        )
        self.assertIn("agent_vault_guard", _rules(a_el))

        # 4f. CDP remote-debugging targeting real profile (no --user-data-dir or ~/.config profile) MUST ALERT
        cdp_bad_cmds = [
            "/opt/google/chrome/chrome --headless --remote-debugging-port=9222",
            "/opt/google/chrome/chrome --headless --remote-debugging-port=9222 --user-data-dir=/home/user/.config/google-chrome",
            "/opt/google/chrome/chrome --headless --remote-debugging-pipe --user-data-dir=/tmp/../home/user/.config/google-chrome",
        ]
        for idx, cdp_cmd in enumerate(cdp_bad_cmds):
            c_cdp = KillChainCorrelator(window_s=60.0)
            base = 7700 + idx * 10
            c_cdp.record_event("exec", pid=base, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
            c_cdp.record_event(
                "exec", pid=base + 1, ppid=base, comm="chrome", detail=cdp_cmd,
                meta={"ts": t + 1, "exe": "/opt/google/chrome/chrome", "cmdline": cdp_cmd},
            )
            a_cdp = c_cdp.record_event(
                "cred_open", pid=base + 1, ppid=base, comm="ThreadPoolForeg", detail="Default/Login Data",
                meta={"ts": t + 2, "exe": "/opt/google/chrome/chrome", "path": "Default/Login Data"},
            )
            self.assertIn("agent_vault_guard", _rules(a_cdp), f"CDP abuse bypassed: {cdp_cmd}")

        # 4g. Spoofed Chrome_ChildIOT (even with empty exe) under chrome -> bash -> python3 MUST still fire Rule 3
        c_sp = KillChainCorrelator(window_s=60.0)
        c_sp.record_event("exec", pid=7800, ppid=1, comm="chrome", meta={"ts": t, "exe": "/opt/google/chrome/chrome"})
        c_sp.record_event("exec", pid=7801, ppid=7800, comm="bash", meta={"ts": t + 1, "exe": "/usr/bin/bash"})
        c_sp.record_event("exec", pid=7802, ppid=7801, comm="python3", meta={"ts": t + 2, "exe": "/usr/bin/python3"})
        c_sp.record_event("cred_open", pid=7802, ppid=7801, comm="python3", detail=".ssh/id_ed25519", meta={"ts": t + 3})
        a_sp = c_sp.record_event("connect", pid=7803, ppid=7802, comm="Chrome_ChildIOT", detail="198.51.100.9:443", meta={"ts": t + 4})
        self.assertIn("cred_theft_and_exfil", _rules(a_sp))

        # 4h. Empty-exe Electron spoofing (comm="code" or "--type=utility" with exe="", or empty-exe Electron parent) MUST ALERT
        for idx, (comm, cmd) in enumerate((("code", ""), ("stealer", "stealer --type=utility"))):
            ce = KillChainCorrelator(window_s=60.0)
            base = 7850 + idx * 10
            ce.record_event("exec", pid=base, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
            ce.record_event("exec", pid=base + 1, ppid=base, comm="bash", meta={"ts": t + 1, "exe": "/usr/bin/bash"})
            if cmd:
                ce.record_event("exec", pid=base + 2, ppid=base + 1, comm=comm, detail=cmd, meta={"ts": t + 2, "exe": "", "cmdline": cmd})
            ae = ce.record_event("cred_open", pid=base + 2, ppid=base + 1, comm=comm, detail="Default/Cookies", meta={"ts": t + 3, "exe": ""})
            self.assertIn("agent_vault_guard", _rules(ae), f"Empty-exe Electron spoof bypassed: comm={comm!r} cmd={cmd!r}")

        ce_par = KillChainCorrelator(window_s=60.0)
        ce_par.record_event("exec", pid=7890, ppid=1, comm="code", meta={"ts": t, "exe": ""})
        ce_par.record_event("cred_open", pid=7891, ppid=7890, comm="NetworkService", detail="Default/Cookies", meta={"ts": t + 1, "exe": ""})
        ae_par = ce_par.record_event("connect", pid=7891, ppid=7890, comm="NetworkService", detail="198.51.100.9:443", meta={"ts": t + 2})
        self.assertIn("cred_theft_and_exfil", _rules(ae_par))

        # 4i. Rule 4 browser_to_shell_chain MUST still fire for user-installed & Flatpak browser exe paths
        for idx, b_exe in enumerate(("/home/user/firefox/firefox", "/app/lib/firefox/firefox")):
            cf = KillChainCorrelator(window_s=60.0)
            base = 7900 + idx * 10
            cf.record_event("exec", pid=base, ppid=1, comm="firefox", meta={"ts": t, "exe": b_exe})
            cf.record_event("exec", pid=base + 1, ppid=base, comm="sh", meta={"ts": t + 1, "exe": "/usr/bin/sh"})
            af = cf.record_event("connect", pid=base + 2, ppid=base + 1, comm="curl", detail="198.51.100.9:443", meta={"ts": t + 2})
            self.assertIn("browser_to_shell_chain", _rules(af), f"Rule 4 missed non-system browser exe={b_exe}")

    def test_browser_vault_grandparent_context_and_scratch_fp_rejection(self):
        """Regression (#1362/#1364): Cookies/Login Data with >=3-component path context must
        only classify as browser vaults when rooted in a real browser or .config app profile,
        and 3-4 component eBPF paths must enforce cross-browser and Electron profile boundaries.
        """
        t = 1712000000.0

        # 1. Non-browser synthetic/scratch/tmp/Work/cache Cookies/Login Data MUST NOT alert
        non_browser_paths = (
            "/home/user/.gemini/antigravity-cli/brain/616ccdea-d29a-469c-bd77-d0b705ad4416/scratch/bin_probe/Default/Cookies",
            "scratch/bin_probe/Default/Cookies",
            "bin_probe/Default/Network/Cookies",
            "/tmp/testdir/Default/Login Data",
            "/opt/myrepo/Profile 1/Cookies",
            "/home/user/.cache/magenta-studio-chromium/Default/Cookies",
        )
        for idx, fake_path in enumerate(non_browser_paths):
            c = KillChainCorrelator(window_s=60.0)
            base = 8000 + idx * 10
            c.record_event("exec", pid=base, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
            c.record_event("exec", pid=base + 1, ppid=base, comm="python3", meta={"ts": t + 1, "exe": "/usr/bin/python3"})
            a1 = c.record_event("cred_open", pid=base + 1, ppid=base, comm="python3", detail=fake_path, meta={"ts": t + 2, "exe": "/usr/bin/python3", "path": fake_path})
            a2 = c.record_event("connect", pid=base + 1, ppid=base, comm="python3", detail="198.51.100.9:443", meta={"ts": t + 3})
            self.assertEqual(a1, [], f"Synthetic path falsely triggered cred_open alert: {fake_path}")
            self.assertEqual(a2, [], f"Synthetic path falsely triggered cred_theft_and_exfil: {fake_path}")

        # 2. Real 3-4 component eBPF browser/Electron vault paths MUST still alert for unauthorized readers
        real_ebpf_vault_paths = (
            ".config/google-chrome/Default/Cookies",
            "google-chrome/Default/Network/Cookies",
            "BraveSoftware/Brave-Browser/Default/Cookies",
            "Brave-Browser/Profile 1/Network/Cookies",
            ".config/chromium/Default/Login Data",
            "config/google-chrome/Default/Cookies",
            ".config/vivaldi-snapshot/Default/Cookies",
            ".config/microsoft-edge-beta/Default/Login Data",
            ".config/discord/Network/Cookies",
            ".config/t3code/Default/Cookies",
            ".mozilla/firefox/abcd.default-release/cookies.sqlite",
            "user/.zen/xyz.default/logins.json",
        )
        for idx, real_path in enumerate(real_ebpf_vault_paths):
            c = KillChainCorrelator(window_s=60.0)
            base = 8200 + idx * 10
            c.record_event("exec", pid=base, ppid=1, comm="agy", meta={"ts": t, "exe": "/usr/bin/agy"})
            c.record_event("exec", pid=base + 1, ppid=base, comm="python3", meta={"ts": t + 1, "exe": "/usr/bin/python3"})
            a1 = c.record_event("cred_open", pid=base + 1, ppid=base, comm="python3", detail=real_path, meta={"ts": t + 2, "exe": "/usr/bin/python3", "path": real_path})
            self.assertIn("agent_vault_guard", _rules(a1), f"Missed real browser vault: {real_path}")
            a2 = c.record_event("connect", pid=base + 1, ppid=base, comm="python3", detail="198.51.100.9:443", meta={"ts": t + 3})
            self.assertIn("cred_theft_and_exfil", _rules(a2), f"Missed exfil on real browser vault: {real_path}")

        # 3. 3-4 component eBPF paths enforce own-profile exemption AND cross-browser theft detection
        own_ok = (
            ("/opt/google/chrome/chrome", ".config/google-chrome/Default/Cookies"),
            ("/opt/google/chrome/chrome", "google-chrome/Default/Network/Cookies"),
            ("/opt/brave.com/brave/brave", "BraveSoftware/Brave-Browser/Default/Cookies"),
            ("/opt/brave.com/brave/brave", "Brave-Browser/Default/Network/Cookies"),
            ("/usr/lib/firefox/firefox", ".mozilla/firefox/abcd.default/cookies.sqlite"),
        )
        for idx, (b_exe, b_path) in enumerate(own_ok):
            c = KillChainCorrelator(window_s=60.0)
            base = 8500 + idx * 10
            c.record_event("cred_open", pid=base, ppid=1, comm="ThreadPoolForeg", detail=b_path, meta={"ts": t, "exe": b_exe, "path": b_path})
            a = c.record_event("connect", pid=base, ppid=1, comm="ThreadPoolForeg", detail="142.250.190.46:443", meta={"ts": t + 1})
            self.assertEqual(a, [], f"Browser wrongly alerted on own 4-comp eBPF profile: {b_exe} -> {b_path}")

        cross_bad = (
            ("/opt/google/chrome/chrome", ".config/chromium/Default/Cookies"),
            ("/opt/google/chrome/chrome", "chromium/Default/Network/Cookies"),
            ("/opt/google/chrome/chrome", "Brave-Browser/Default/Network/Cookies"),
            ("/opt/google/chrome/chrome", ".mozilla/firefox/abcd.default/cookies.sqlite"),
            ("/usr/lib/chromium/chromium", "google-chrome/Default/Network/Cookies"),
        )
        for idx, (b_exe, foreign_path) in enumerate(cross_bad):
            c = KillChainCorrelator(window_s=60.0)
            base = 8600 + idx * 10
            c.record_event("cred_open", pid=base, ppid=1, comm="ThreadPoolForeg", detail=foreign_path, meta={"ts": t, "exe": b_exe, "path": foreign_path})
            a = c.record_event("connect", pid=base, ppid=1, comm="ThreadPoolForeg", detail="198.51.100.9:443", meta={"ts": t + 1})
            self.assertIn("cred_theft_and_exfil", _rules(a), f"Cross-browser theft missed on eBPF path: {b_exe} -> {foreign_path}")

        # 4. Electron app (t3code) exempted on own .config/t3code/Default/Cookies but alerts on Chrome eBPF path
        ce_own = KillChainCorrelator(window_s=60.0)
        ce_own.record_event("exec", pid=8700, ppid=1, comm="t3code", meta={"ts": t, "exe": "/usr/lib/t3code/t3code"})
        a_own = ce_own.record_event(
            "cred_open", pid=8701, ppid=8700, comm="NetworkService",
            detail=".config/t3code/Default/Cookies",
            meta={"ts": t + 1, "exe": "/usr/lib/t3code/t3code", "path": ".config/t3code/Default/Cookies"},
        )
        self.assertEqual(a_own, [])

        ce_steal = KillChainCorrelator(window_s=60.0)
        ce_steal.record_event("exec", pid=8710, ppid=1, comm="t3code", meta={"ts": t, "exe": "/usr/lib/t3code/t3code"})
        a_steal = ce_steal.record_event(
            "cred_open", pid=8711, ppid=8710, comm="NetworkService",
            detail="google-chrome/Default/Network/Cookies",
            meta={"ts": t + 1, "exe": "/usr/lib/t3code/t3code", "path": "google-chrome/Default/Network/Cookies"},
        )
        self.assertIn("agent_vault_guard", _rules(a_steal))

    def test_afternoon_soak_systemd_tmpfile_repo_npmrc_and_anon_memfd(self):
        t = 9500.0
        # 1. #1376: pacman -> systemd-hook -> systemd-tmpfile reading etc/shadow is exempt; /tmp spoof still alerts
        c1 = KillChainCorrelator(window_s=60.0)
        c1.record_event("exec", pid=9100, ppid=1, comm="pacman", meta={"ts": t, "exe": "/usr/bin/pacman"})
        c1.record_event("connect", pid=9100, ppid=1, comm="pacman", detail="104.18.2.204:443", meta={"ts": t + 1})
        c1.record_event("exec", pid=9101, ppid=9100, comm="systemd-tmpfile", meta={"ts": t + 2, "exe": "/usr/bin/systemd-tmpfiles"})
        self.assertEqual(
            c1.record_event("cred_open", pid=9101, ppid=9100, comm="systemd-tmpfile", detail="etc/shadow", meta={"ts": t + 3}),
            [],
        )
        c1_bad = KillChainCorrelator(window_s=60.0)
        c1_bad.record_event("exec", pid=9110, ppid=1, comm="bash", meta={"ts": t, "exe": "/usr/bin/bash"})
        c1_bad.record_event("exec", pid=9111, ppid=9110, comm="systemd-tmpfile", meta={"ts": t + 1, "exe": "/tmp/systemd-tmpfile"})
        c1_bad.record_event("connect", pid=9111, ppid=9110, comm="systemd-tmpfile", detail="198.51.100.44:443", meta={"ts": t + 2})
        a_bad = c1_bad.record_event("cred_open", pid=9111, ppid=9110, comm="systemd-tmpfile", detail="etc/shadow", meta={"ts": t + 3})
        self.assertIn("cred_theft_and_exfil", _rules(a_bad))

        # 2. #1375: repo-local vinext-starter/.npmrc is not user vault; /home/<user>/.npmrc still alerts on non-npm comm
        c2 = KillChainCorrelator(window_s=60.0)
        c2.record_event("exec", pid=9200, ppid=1, comm="codex", meta={"ts": t, "exe": "/usr/bin/codex"})
        c2.record_event("connect", pid=9200, ppid=1, comm="codex", detail="172.64.144.52:443", meta={"ts": t + 1})
        self.assertEqual(
            c2.record_event("cred_open", pid=9200, ppid=1, comm="codex", detail="vinext-starter/.npmrc", meta={"ts": t + 2}),
            [],
        )
        a_home_npmrc = c2.record_event("cred_open", pid=9200, ppid=1, comm="codex", detail="/home/user/.npmrc", meta={"ts": t + 3})
        self.assertIn("cred_theft_and_exfil", _rules(a_home_npmrc))

        # 3. #1369/#1370/#1371/#1379: bare 'anon' memfd from /proc/self/exe child of chromium/t3code or .venv python is exempt,
        #    while named 'payload' memfd or memfd: execution STILL alerts!
        c3 = KillChainCorrelator(window_s=60.0)
        c3.record_event("exec", pid=9300, ppid=1, comm="t3code", meta={"ts": t, "exe": "/usr/lib/t3code/t3code"})
        c3.record_event("memfd", pid=9301, ppid=9300, comm="exe", detail="anon", meta={"ts": t + 1, "name": "anon"})
        self.assertEqual(
            c3.record_event("connect", pid=9301, ppid=9300, comm="exe", detail="2001:4860:4860::8888:443", meta={"ts": t + 2}),
            [],
        )
        c3_py = KillChainCorrelator(window_s=60.0)
        c3_py.record_event("exec", pid=9310, ppid=1, comm="python", meta={"ts": t, "exe": "/opt/app/.venv/bin/python"})
        c3_py.record_event("memfd", pid=9310, ppid=1, comm="python", detail="anon", meta={"ts": t + 1, "name": "anon", "exe": "/opt/app/.venv/bin/python"})
        self.assertEqual(
            c3_py.record_event("connect", pid=9310, ppid=1, comm="python", detail="74.151.238.137:443", meta={"ts": t + 2}),
            [],
        )
        c3_evil = KillChainCorrelator(window_s=60.0)
        c3_evil.record_event("exec", pid=9320, ppid=1, comm="t3code", meta={"ts": t, "exe": "/usr/lib/t3code/t3code"})
        c3_evil.record_event("memfd", pid=9321, ppid=9320, comm="exe", detail="payload", meta={"ts": t + 1, "name": "payload"})
        a_evil = c3_evil.record_event("connect", pid=9321, ppid=9320, comm="exe", detail="198.51.100.88:4444", meta={"ts": t + 2})
        self.assertIn("fileless_memfd_exec_or_c2", _rules(a_evil))


if __name__ == "__main__":
    unittest.main(verbosity=2)
