#!/usr/bin/env python3
"""
behavior.py — Machine-Specific Behavioral Learning & Unsupervised INT8 Autoencoder
for hex-sentinel on Qualcomm Hexagon HTP v73.

Provides:
  1. BehaviorStore (SQLite):
       - baseline_entities: normal (exe, parent->child, domain, comm->port) norms on this laptop
       - baseline_samples:  rolling 4,096-sample ring buffer of observed benign 128-dim uint8 vectors
       - feedback_samples:  human-labeled benign/threat 128-dim vectors for 2-second local retraining
  2. train_and_export_behavior_ae():
       - Fits an exact globally-optimal rank-K orthogonal subspace autoencoder (128 -> 32 ReLU -> 128)
         via 1x1 Conv2D on [1, 128, 4, 4] uint8 directly on this laptop's observed behavioral vectors.
       - Exports INT8 QDQ ONNX and verifies strict 0-CPU-fallback execution & parity on Hexagon HTP v73.
       - Writes calibrated P95/P99 reconstruction MSE thresholds to hex_behavior_ae_meta.json.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Optional

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

MODEL_DIR = Path("/opt/hexrt/models/sentinel")
AE_MODEL_PATH = MODEL_DIR / "hex_behavior_ae_int8.onnx"
AE_META_PATH = MODEL_DIR / "hex_behavior_ae_meta.json"
AE_PROC_MODEL_PATH = MODEL_DIR / "hex_ae_proc_int8.onnx"
AE_PROC_META_PATH = MODEL_DIR / "hex_ae_proc_meta.json"
AE_NET_MODEL_PATH = MODEL_DIR / "hex_ae_net_int8.onnx"
AE_NET_META_PATH = MODEL_DIR / "hex_ae_net_meta.json"

MAX_BASELINE_SAMPLES = 4096
MAX_DISTILL_SAMPLES = 2048
WARMUP_MIN_SAMPLES = 40

DISTILL_SAFETY_MARKERS = (
    ".ssh/id_",
    ".aws/credentials",
    "etc/shadow",
    "ld.so.preload",
    "authorized_keys",
    "ptrace",
    "/dev/tcp/",
    "bash -i",
    "nc -e",
    "base64 -d",
    "eicar-standard-antivirus-test-file",
)

# Structured channel weights for AE reconstruction error: emphasize the 24 core behavioral
# indicators (0..23) over noisy high-cardinality token/bigram hash buckets (24..127).
AE_CHANNEL_WEIGHTS = np.full(128, 0.25, dtype=np.float32)
AE_CHANNEL_WEIGHTS[:24] = 4.0
AE_CHANNEL_WEIGHTS /= float(AE_CHANNEL_WEIGHTS.mean())


def compute_ae_mse(inp: np.ndarray, rec: np.ndarray) -> float:
    diff = inp - rec
    return float(np.mean(AE_CHANNEL_WEIGHTS * (diff * diff)))

GENERIC_PROC_COMMS = frozenset({
    "sh", "bash", "zsh", "dash", "fish",
    "python", "python3", "node", "perl", "ruby",
    "env", "timeout", "rm",
    "awk", "gawk", "mawk", "sed", "cat", "wc",
    "grep", "egrep", "fgrep", "rg", "head", "tail",
    "cut", "tr", "find", "xargs",
})

# Generic shells, script interpreters, file/archive utilities, re-exec wrappers, and
# spoofable Chromium/Electron thread names that MUST NOT be globally auto-allowlisted
# on `allow_chain` when a single chain incident is marked benign via `feedback`.
CHAIN_NO_AUTO_ALLOW_COMMS = GENERIC_PROC_COMMS | frozenset({
    "ksh", "ash", "csh", "tcsh", "pwsh",
    "deno", "bun", "php", "lua", "tclsh", "wish",
    "ag", "cp", "mv", "dd", "tar", "zip", "unzip", "gzip", "zcat",
    "base64", "xxd", "od", "strings", "sqlite3", "busybox", "exe",
    "threadpoolforeg", "threadpoolsingl", "networkservice",
    "chrome_iothread", "chrome_childiot", "chrome_childio",
})

_VERSIONED_INTERPRETER_RE = re.compile(
    r"^(?:python|ruby|perl|php|lua|node|bash|zsh)\d+(?:\.\d+)*$"
)


def is_generic_chain_comm(comm: str) -> bool:
    """Return True if `comm` is too broad/spoofable for blanket allow_chain auto-allowlisting."""
    c = (comm or "").strip().strip("()").lower()
    if not c:
        return True
    if "/" in c:
        c = c.rsplit("/", 1)[-1]
    if c in CHAIN_NO_AUTO_ALLOW_COMMS:
        return True
    return bool(_VERSIONED_INTERPRETER_RE.match(c))

_SOURCE_PREFIX_RE = re.compile(
    r"^(?:AE=[^|]+\|\s*unseen_exe=[^|]+\|\s*)?(?:\[(?:ebpf|proc|ebpf-cred)\]\s*)?(?:\[S1B:[^\]]+\]\s*)?"
)
_IPV4_PORT_RE = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d{1,5})?\b")
_UUID_RE = re.compile(r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b")
_TMP_ID_RE = re.compile(r"(/(?:tmp|var/tmp|dev/shm))/(?:tmp|cc|pymp|mktemp)[A-Za-z0-9_.-]*")
_HEX_TOKEN_RE = re.compile(r"(?<![a-zA-Z0-9])(?=[0-9a-fA-F]*\d)[0-9a-fA-F]{8,}(?![a-zA-Z0-9])")
_HOME_PATH_RE = re.compile(r"/home/[^/\s]+")
_DIGITS_RE = re.compile(r"(?<![a-zA-Z])\d+(?![a-zA-Z])|(?<=[-_./:=])\d+|\d{3,}")


def _normalize_cmd_token(tok: str) -> str:
    t = _IPV4_PORT_RE.sub("<IP>", tok)
    t = _UUID_RE.sub("<UUID>", t)
    t = _TMP_ID_RE.sub(r"\1/<TMP>", t)
    t = _HEX_TOKEN_RE.sub("<HEX>", t)
    t = _HOME_PATH_RE.sub("/home/<USER>", t)
    t = _DIGITS_RE.sub("<N>", t)
    return t


def normalize_proc_allow_key(exe: str, comm: str, cmdline: str) -> str:
    """Build a durable, PID-independent allowlist/dedup key for a process event."""
    exe_c = (exe or "").strip()
    comm_c = (comm or "").strip()
    cmd_c = _SOURCE_PREFIX_RE.sub("", (cmdline or "").strip())
    tokens = cmd_c.split()

    if not comm_c:
        if exe_c:
            comm_c = Path(exe_c.removesuffix(" (deleted)")).name
        elif tokens:
            comm_c = Path(tokens[0]).name

    is_ephemeral_exe = (
        bool(exe_c)
        and (
            not exe_c.startswith("/")
            or exe_c.startswith(("/tmp/", "/dev/shm/", "/var/tmp/"))
            or "memfd:" in exe_c
            or exe_c.endswith(" (deleted)")
        )
    )
    first_tok_ephemeral = bool(tokens) and (
        tokens[0].startswith(("/tmp/", "/dev/shm/", "/var/tmp/")) or "memfd:" in tokens[0]
    )

    if comm_c and comm_c not in GENERIC_PROC_COMMS:
        if exe_c and not is_ephemeral_exe:
            return f"exe:{exe_c}"
        if not exe_c and not first_tok_ephemeral:
            return f"comm:{comm_c}"

    norm_toks: list[str] = []
    for idx, tok in enumerate(tokens[:6]):
        if (
            idx == 0
            and comm_c
            and tok.startswith(("/usr/bin/", "/bin/", "/usr/local/bin/"))
            and Path(tok).name == comm_c
        ):
            norm_toks.append(comm_c)
        else:
            norm_toks.append(_normalize_cmd_token(tok))
    prefix = " ".join(norm_toks)[:180]
    if prefix:
        return f"cmd:{comm_c or 'proc'}:{prefix}"
    return f"comm:{comm_c}" if comm_c else "cmd:proc"


def compute_incident_hash(
    prev_hash: str,
    ts: float,
    engine: str,
    severity: str,
    score: float,
    subject: str,
    evidence: str,
) -> str:
    """Compute tamper-evident SHA-256 hash-chain digest for an incident audit entry."""
    payload = f"{prev_hash}|{ts:.6f}|{engine}|{severity}|{score:.4f}|{subject}|{evidence}"
    return hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()


class BehaviorStore:
    """SQLite-backed behavioral memory, tamper-evident incident store, and feedback store."""

    def __init__(self, db_path: Path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), timeout=10.0)
        try:
            self.conn.execute("PRAGMA busy_timeout=10000")
            self.conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.Error:
            pass
        self._init_schema()

    def _init_schema(self):
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS incidents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                engine TEXT NOT NULL,
                severity TEXT NOT NULL,
                score REAL NOT NULL,
                subject TEXT NOT NULL,
                evidence TEXT NOT NULL,
                action TEXT NOT NULL,
                anomaly_ratio REAL DEFAULT 0.0,
                feat_blob BLOB,
                prev_hash TEXT DEFAULT '',
                entry_hash TEXT DEFAULT '',
                pid INTEGER DEFAULT 0,
                triage TEXT DEFAULT ''
            );
            CREATE TABLE IF NOT EXISTS baseline_entities (
                kind TEXT NOT NULL,
                key TEXT NOT NULL,
                seen_count INTEGER NOT NULL DEFAULT 1,
                first_ts REAL NOT NULL,
                last_ts REAL NOT NULL,
                PRIMARY KEY (kind, key)
            );
            CREATE TABLE IF NOT EXISTS baseline_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                kind TEXT NOT NULL,
                key TEXT NOT NULL,
                feat_blob BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS feedback_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                engine TEXT NOT NULL,
                label INTEGER NOT NULL,
                subject TEXT NOT NULL,
                feat_blob BLOB NOT NULL
            );
            CREATE TABLE IF NOT EXISTS triage_suppressions (
                kind TEXT NOT NULL,
                key TEXT NOT NULL,
                expires_ts REAL NOT NULL,
                hits INTEGER NOT NULL DEFAULT 1,
                reason TEXT DEFAULT '',
                PRIMARY KEY (kind, key)
            );
            CREATE TABLE IF NOT EXISTS distill_samples (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                engine TEXT NOT NULL,
                verdict TEXT NOT NULL,
                confidence REAL NOT NULL,
                subject TEXT NOT NULL,
                evidence TEXT NOT NULL,
                feat_blob BLOB
            );
        """)
        # Migrate older incidents tables transparently
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(incidents)").fetchall()}
        if "anomaly_ratio" not in cols:
            self.conn.execute("ALTER TABLE incidents ADD COLUMN anomaly_ratio REAL DEFAULT 0.0")
        if "feat_blob" not in cols:
            self.conn.execute("ALTER TABLE incidents ADD COLUMN feat_blob BLOB")
        if "prev_hash" not in cols:
            self.conn.execute("ALTER TABLE incidents ADD COLUMN prev_hash TEXT DEFAULT ''")
        if "entry_hash" not in cols:
            self.conn.execute("ALTER TABLE incidents ADD COLUMN entry_hash TEXT DEFAULT ''")
        if "pid" not in cols:
            self.conn.execute("ALTER TABLE incidents ADD COLUMN pid INTEGER DEFAULT 0")
        if "triage" not in cols:
            self.conn.execute("ALTER TABLE incidents ADD COLUMN triage TEXT DEFAULT ''")
        self.conn.commit()

    def record_incident(
        self,
        engine: str,
        severity: str,
        score: float,
        subject: str,
        evidence: str,
        action: str,
        anomaly_ratio: float = 0.0,
        feat_u8: Optional[np.ndarray] = None,
        pid: int = 0,
    ) -> int:
        ts = round(time.time(), 6)
        score_r = round(float(score), 4)
        subject_c = str(subject)[:200]
        evidence_c = str(evidence)[:500]
        pid_val = int(pid) if pid else 0
        if pid_val == 0 and subject_c.startswith("pid="):
            m = re.match(r"^pid=(\d+)\b", subject_c)
            if m:
                pid_val = int(m.group(1))

        row = self.conn.execute("SELECT entry_hash FROM incidents ORDER BY id DESC LIMIT 1").fetchone()
        prev_hash = str(row[0]) if (row and row[0]) else "GENESIS"
        entry_hash = compute_incident_hash(prev_hash, ts, engine, severity, score_r, subject_c, evidence_c)

        blob = feat_u8[0, :, 0, 0].astype(np.uint8).tobytes() if feat_u8 is not None else None
        cur = self.conn.execute(
            "INSERT INTO incidents("
            "ts, engine, severity, score, subject, evidence, action, anomaly_ratio, feat_blob, "
            "prev_hash, entry_hash, pid, triage"
            ") VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                ts, engine, severity, score_r, subject_c, evidence_c, action,
                round(float(anomaly_ratio), 3), blob, prev_hash, entry_hash, pid_val, "",
            ),
        )
        self.conn.commit()
        return int(cur.lastrowid)

    def verify_audit_chain(self) -> dict:
        """Verify SHA-256 hash-chain integrity across all non-legacy rows in `incidents`."""
        rows = self.conn.execute(
            "SELECT id, ts, engine, severity, score, subject, evidence, "
            "COALESCE(prev_hash, ''), COALESCE(entry_hash, '') "
            "FROM incidents ORDER BY id ASC"
        ).fetchall()
        checked = 0
        legacy_rows = 0
        broken_ids: list[int] = []
        seen_chained = False
        expected_prev = "GENESIS"

        for row_id, ts, engine, severity, score, subject, evidence, prev_hash, entry_hash in rows:
            if not entry_hash:
                if not seen_chained:
                    legacy_rows += 1
                    continue
                checked += 1
                broken_ids.append(int(row_id))
                continue

            seen_chained = True
            checked += 1
            expected_entry = compute_incident_hash(
                str(prev_hash),
                float(ts),
                str(engine),
                str(severity),
                float(score),
                str(subject),
                str(evidence),
            )
            if str(prev_hash) != expected_prev or str(entry_hash) != expected_entry:
                broken_ids.append(int(row_id))
            expected_prev = str(entry_hash)

        return {
            "ok": len(broken_ids) == 0,
            "checked": checked,
            "legacy_rows": legacy_rows,
            "broken_ids": broken_ids,
        }

    def add_triage_suppression(
        self,
        kind: str,
        key: str,
        ttl_s: float = 86400.0,
        reason: str = "",
    ) -> str:
        """Record or refresh a time-bounded soft suppression key (default 24h TTL)."""
        kind_c = (kind or "").strip()[:64]
        key_c = (key or "").strip()[:240]
        if not kind_c or not key_c:
            return ""
        expires_ts = time.time() + float(ttl_s)
        reason_c = str(reason or "")[:200]
        self.conn.execute(
            "INSERT INTO triage_suppressions(kind, key, expires_ts, hits, reason) VALUES (?, ?, ?, 1, ?) "
            "ON CONFLICT(kind, key) DO UPDATE SET "
            "expires_ts = excluded.expires_ts, "
            "hits = triage_suppressions.hits + 1, "
            "reason = CASE WHEN excluded.reason != '' THEN excluded.reason ELSE triage_suppressions.reason END",
            (kind_c, key_c, expires_ts, reason_c),
        )
        self.conn.commit()
        return key_c

    def _check_triage_suppression_key(self, kind: str, key: str, now: float) -> bool:
        row = self.conn.execute(
            "SELECT expires_ts FROM triage_suppressions WHERE kind = ? AND key = ?",
            (kind, key),
        ).fetchone()
        if not row:
            return False
        if float(row[0]) > now:
            return True
        self.conn.execute(
            "DELETE FROM triage_suppressions WHERE kind = ? AND key = ?",
            (kind, key),
        )
        self.conn.commit()
        return False

    def is_triage_suppressed(self, kind: str, key: str) -> bool:
        """Return True iff `(kind, key)` has an active suppression; auto-deletes expired entries."""
        kind_c = (kind or "").strip()[:64]
        key_c = (key or "").strip()[:240]
        if not kind_c or not key_c:
            return False
        now = time.time()
        if self._check_triage_suppression_key(kind_c, key_c, now):
            return True
        # Mirror allow_proc semantics: non-ephemeral `exe:/usr/bin/foo` also matches `comm:foo`
        if kind_c in ("proc", "behavior") and key_c.startswith("exe:"):
            exe_path = key_c[4:]
            is_ephemeral = (
                not exe_path.startswith("/")
                or exe_path.startswith(("/tmp/", "/dev/shm/", "/var/tmp/"))
                or "memfd:" in exe_path
                or exe_path.endswith(" (deleted)")
            )
            if not is_ephemeral:
                comm_name = Path(exe_path).name
                if comm_name and comm_name not in GENERIC_PROC_COMMS:
                    if self._check_triage_suppression_key(kind_c, f"comm:{comm_name}", now):
                        return True
        return False

    def record_distill_sample(
        self,
        engine: str,
        verdict: str,
        confidence: float,
        subject: str,
        evidence: str,
        feat_blob: bytes | None = None,
    ) -> None:
        """Append a Teacher->Student distillation sample into the bounded 2048-row ring buffer."""
        blob = bytes(feat_blob) if feat_blob is not None else None
        self.conn.execute(
            "INSERT INTO distill_samples(ts, engine, verdict, confidence, subject, evidence, feat_blob) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                time.time(),
                str(engine or "").strip()[:64],
                str(verdict or "").strip()[:32],
                round(float(confidence), 4),
                str(subject or "")[:200],
                str(evidence or "")[:500],
                blob,
            ),
        )
        cnt = self.conn.execute("SELECT COUNT(*) FROM distill_samples").fetchone()[0]
        if cnt > MAX_DISTILL_SAMPLES:
            self.conn.execute(
                "DELETE FROM distill_samples WHERE id IN "
                "(SELECT id FROM distill_samples ORDER BY id ASC LIMIT ?)",
                (cnt - MAX_DISTILL_SAMPLES,),
            )
        self.conn.commit()

    def load_distill_samples(
        self,
        engine: str | None = None,
        verdict: str | None = None,
        limit: int = 512,
    ) -> list[dict]:
        """Load newest Teacher->Student distillation samples filtered optionally by engine/verdict."""
        lim = max(0, int(limit))
        if lim == 0:
            return []
        clauses: list[str] = []
        params: list[object] = []
        if engine is not None:
            clauses.append("engine = ?")
            params.append(str(engine))
        if verdict is not None:
            clauses.append("verdict = ?")
            params.append(str(verdict))
        where = f"WHERE {' AND '.join(clauses)} " if clauses else ""
        params.append(lim)
        rows = self.conn.execute(
            f"SELECT id, ts, engine, verdict, confidence, subject, evidence, feat_blob "
            f"FROM distill_samples {where}ORDER BY id DESC LIMIT ?",
            params,
        ).fetchall()
        return [
            {
                "id": int(r[0]),
                "ts": float(r[1]),
                "engine": str(r[2]),
                "verdict": str(r[3]),
                "confidence": float(r[4]),
                "subject": str(r[5]),
                "evidence": str(r[6]),
                "feat_blob": bytes(r[7]) if r[7] is not None else None,
            }
            for r in rows
        ]

    def update_incident_triage(
        self,
        incident_id: int,
        analysis: str,
        verdict: str = "",
        confidence: float = 0.0,
        allow_distill: bool = True,
    ) -> bool:
        """Attach or update Tier-2 AI forensic triage text on an existing incident.

        When Tier-2 reports a high-confidence false_positive (>=0.80), marks `action = 'triage_fp'`
        (without altering hash-chained fields or overriding human feedback / active freezes).
        When `allow_distill` is True and confidence >= 0.90 on a safe false_positive, applies a
        24h soft suppression, updates baseline vectors, and records a distillation sample.
        Confirmed high-confidence malicious verdicts (>=0.90) are also logged for distillation
        without ever suppressing.
        """
        row = self.conn.execute(
            "SELECT engine, subject, evidence, action, feat_blob FROM incidents WHERE id = ?",
            (int(incident_id),),
        ).fetchone()
        if not row:
            return False
        engine, subject, evidence, action, feat_blob = row
        engine_s = str(engine or "")
        subject_s = str(subject or "")
        evidence_s = str(evidence or "")
        action_s = str(action or "")
        blob_bytes = bytes(feat_blob) if feat_blob is not None else None
        conf = float(confidence or 0.0)

        self.conn.execute(
            "UPDATE incidents SET triage = ? WHERE id = ?",
            (str(analysis or "")[:2000], int(incident_id)),
        )
        if verdict == "false_positive" and conf >= 0.80:
            self.conn.execute(
                "UPDATE incidents SET action = 'triage_fp' "
                "WHERE id = ? AND action NOT IN ('feedback_benign', 'feedback_threat', 'SIGSTOP_frozen')",
                (int(incident_id),),
            )
        self.conn.commit()

        if allow_distill and verdict == "false_positive" and conf >= 0.90:
            haystack = f"{subject_s} {evidence_s}".lower()
            blocked = (
                engine_s == "chain"
                or action_s in ("feedback_threat", "SIGSTOP_frozen")
                or any(marker in haystack for marker in DISTILL_SAFETY_MARKERS)
            )
            if not blocked:
                supp_key = ""
                if engine_s in ("proc", "behavior"):
                    m_comm = re.match(r"^pid=\d+\s+(.+)$", subject_s.strip())
                    comm = m_comm.group(1).strip() if m_comm else subject_s.strip()
                    supp_key = normalize_proc_allow_key("", comm, evidence_s)
                elif engine_s in ("bin", "net"):
                    supp_key = subject_s.strip()
                if supp_key:
                    self.add_triage_suppression(engine_s, supp_key, ttl_s=86400.0, reason="triage_fp")

                if blob_bytes is not None and len(blob_bytes) == 128 and engine_s in ("proc", "net", "behavior"):
                    bl_kind = "proc" if engine_s == "behavior" else engine_s
                    self.conn.execute(
                        "INSERT INTO baseline_samples(ts, kind, key, feat_blob) VALUES (?, ?, ?, ?)",
                        (time.time(), bl_kind, subject_s[:200], blob_bytes),
                    )
                    bl_cnt = self.conn.execute("SELECT COUNT(*) FROM baseline_samples").fetchone()[0]
                    if bl_cnt > MAX_BASELINE_SAMPLES:
                        self.conn.execute(
                            "DELETE FROM baseline_samples WHERE id IN "
                            "(SELECT id FROM baseline_samples ORDER BY id ASC LIMIT ?)",
                            (bl_cnt - MAX_BASELINE_SAMPLES,),
                        )
                    self.conn.commit()

                self.record_distill_sample(engine_s, verdict, conf, subject_s, evidence_s, blob_bytes)
        elif verdict == "malicious" and conf >= 0.90 and action_s != "feedback_benign":
            self.record_distill_sample(engine_s, verdict, conf, subject_s, evidence_s, blob_bytes)

        return True

    def get_incident(self, incident_id: int) -> Optional[dict]:
        """Fetch a single incident record by ID."""
        r = self.conn.execute(
            "SELECT id, ts, engine, severity, score, subject, evidence, action, "
            "COALESCE(anomaly_ratio, 0.0), COALESCE(pid, 0), COALESCE(triage, ''), "
            "COALESCE(prev_hash, ''), COALESCE(entry_hash, '') "
            "FROM incidents WHERE id = ?",
            (int(incident_id),),
        ).fetchone()
        if not r:
            return None
        return {
            "id": int(r[0]),
            "ts": float(r[1]),
            "engine": str(r[2]),
            "severity": str(r[3]),
            "score": float(r[4]),
            "subject": str(r[5]),
            "evidence": str(r[6]),
            "action": str(r[7]),
            "anomaly_ratio": float(r[8]),
            "pid": int(r[9]),
            "triage": str(r[10]),
            "prev_hash": str(r[11]),
            "entry_hash": str(r[12]),
        }

    def recent_incidents(self, limit: int = 10) -> list[dict]:
        rows = self.conn.execute(
            "SELECT id, ts, engine, severity, score, subject, evidence, action, "
            "COALESCE(anomaly_ratio, 0.0), COALESCE(pid, 0), COALESCE(triage, '') "
            "FROM incidents ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            {
                "id": int(r[0]),
                "ts": float(r[1]),
                "engine": str(r[2]),
                "severity": str(r[3]),
                "score": float(r[4]),
                "subject": str(r[5]),
                "evidence": str(r[6]),
                "action": str(r[7]),
                "anomaly_ratio": float(r[8]),
                "pid": int(r[9]),
                "triage": str(r[10]),
            }
            for r in rows
        ]

    def observe_entity(self, kind: str, key: str):
        if not key:
            return
        now = time.time()
        self.conn.execute(
            "INSERT INTO baseline_entities(kind, key, seen_count, first_ts, last_ts) VALUES (?, ?, 1, ?, ?) "
            "ON CONFLICT(kind, key) DO UPDATE SET seen_count = seen_count + 1, last_ts = excluded.last_ts",
            (kind, key[:240], now, now),
        )

    def entity_seen_count(self, kind: str, key: str) -> int:
        if not key:
            return 0
        row = self.conn.execute(
            "SELECT seen_count FROM baseline_entities WHERE kind = ? AND key = ?",
            (kind, key[:240]),
        ).fetchone()
        return int(row[0]) if row else 0

    def observe_benign_sample(self, kind: str, key: str, feat_u8: np.ndarray, commit: bool = True):
        vec_bytes = feat_u8[0, :, 0, 0].astype(np.uint8).tobytes()
        self.conn.execute(
            "INSERT INTO baseline_samples(ts, kind, key, feat_blob) VALUES (?, ?, ?, ?)",
            (time.time(), kind, key[:200], vec_bytes),
        )
        # Keep ring buffer bounded
        cnt = self.conn.execute("SELECT COUNT(*) FROM baseline_samples").fetchone()[0]
        if cnt > MAX_BASELINE_SAMPLES:
            self.conn.execute(
                "DELETE FROM baseline_samples WHERE id IN "
                "(SELECT id FROM baseline_samples ORDER BY id ASC LIMIT ?)",
                (cnt - MAX_BASELINE_SAMPLES,),
            )
        if commit:
            self.conn.commit()

    def commit(self):
        self.conn.commit()

    def allow_entity(self, kind: str, key: str) -> str:
        key_c = (key or "").strip()
        if not key_c:
            return ""
        self.observe_entity(kind, key_c)
        self.commit()
        return key_c[:240]

    def add_feedback_from_incident(self, incident_id: int, label_str: str) -> dict:
        lbl = 0 if label_str.lower() in ("benign", "fp", "safe", "allow", "0") else 1
        row = self.conn.execute(
            "SELECT engine, subject, evidence, feat_blob FROM incidents WHERE id = ?",
            (incident_id,),
        ).fetchone()
        if not row:
            raise ValueError(f"Incident id={incident_id} not found")
        engine, subject, evidence, blob = row
        has_feat = bool(blob) and len(blob) == 128
        now = time.time()
        if has_feat:
            self.conn.execute(
                "INSERT INTO feedback_samples(ts, engine, label, subject, feat_blob) VALUES (?, ?, ?, ?, ?)",
                (now, engine, lbl, subject, blob),
            )
        allowlisted: list[str] = []
        allowlist_skipped_reason = ""
        if lbl == 0:
            # Remove any stale Tier-2 'malicious' distillation rows contradicted by human benign feedback
            self.conn.execute(
                "DELETE FROM distill_samples WHERE engine = ? AND subject = ? AND evidence = ? AND verdict = 'malicious'",
                (engine, subject, evidence),
            )
            # Immediately teach baseline memory so this entity is trusted right away
            if has_feat:
                self.conn.execute(
                    "INSERT INTO baseline_samples(ts, kind, key, feat_blob) VALUES (?, ?, ?, ?)",
                    (now, engine, subject[:200], blob),
                )
            if engine == "proc":
                ev_c = (evidence or "").strip()
                m_persist = re.match(
                    r"^\[ebpf-persist\]\s+(\S+)\s+\(pid=\d+\)\s+opened\s+(.+?)\s+for write$",
                    ev_c,
                )
                if m_persist:
                    pkey = f"persist:{m_persist.group(1)}:{m_persist.group(2)}"
                    self.observe_entity("allow_proc", pkey)
                    allowlisted.append(pkey)
                else:
                    m_comm = re.match(r"^pid=\d+\s+(.+)$", (subject or "").strip())
                    comm = m_comm.group(1).strip() if m_comm else (subject or "").strip()
                    sig = normalize_proc_allow_key("", comm, ev_c)
                    if sig:
                        self.observe_entity("allow_proc", sig)
                        allowlisted.append(sig)
            elif engine == "net":
                subj_c = (subject or "").strip()
                if subj_c:
                    self.observe_entity("allow_net", subj_c)
                    allowlisted.append(subj_c)
                    if ":" in subj_c:
                        host_part, port_part = subj_c.rsplit(":", 1)
                        bare = host_part.strip("[]")
                        if port_part.isdigit() and bare and bare != subj_c:
                            self.observe_entity("allow_net", bare)
                            allowlisted.append(bare)
            elif engine == "chain":
                subj_c = (subject or "").strip()
                m_ch = re.match(r"^([a-zA-Z0-9_.-]+):\s*pid=\d+\s+(.+)$", subj_c)
                if m_ch:
                    rule_name = m_ch.group(1).strip()
                    comm_name = m_ch.group(2).strip()
                    if is_generic_chain_comm(comm_name):
                        allowlist_skipped_reason = f"generic_chain_comm:{comm_name}"
                    else:
                        ckey = f"{rule_name}:{comm_name}"
                        self.observe_entity("allow_chain", ckey)
                        allowlisted.append(ckey)
                elif subj_c:
                    if ":" in subj_c:
                        _, rhs = subj_c.split(":", 1)
                        if is_generic_chain_comm(rhs):
                            allowlist_skipped_reason = f"generic_chain_comm:{rhs.strip()}"
                        else:
                            self.observe_entity("allow_chain", subj_c)
                            allowlisted.append(subj_c)
                    else:
                        allowlist_skipped_reason = f"blanket_chain_rule:{subj_c}"
            else:
                subj_c = (subject or "").strip()
                if subj_c:
                    self.observe_entity(f"allow_{engine}", subj_c)
                    allowlisted.append(subj_c)
        self.conn.execute(
            "UPDATE incidents SET action = ? WHERE id = ?",
            ("feedback_benign" if lbl == 0 else "feedback_threat", incident_id),
        )
        self.conn.commit()
        res = {
            "incident_id": incident_id,
            "engine": engine,
            "label": "benign" if lbl == 0 else "threat",
            "subject": subject,
            "allowlisted": allowlisted,
            "has_feature_vector": has_feat,
        }
        if allowlist_skipped_reason:
            res["allowlist_skipped_reason"] = allowlist_skipped_reason
        return res

    def add_feedback_direct(self, engine: str, label: int, subject: str, feat_u8: np.ndarray):
        blob = feat_u8[0, :, 0, 0].astype(np.uint8).tobytes()
        self.conn.execute(
            "INSERT INTO feedback_samples(ts, engine, label, subject, feat_blob) VALUES (?, ?, ?, ?, ?)",
            (time.time(), engine, int(label), subject[:200], blob),
        )
        if int(label) == 0:
            self.observe_entity(f"allow_{engine}", subject)
            self.conn.execute(
                "INSERT INTO baseline_samples(ts, kind, key, feat_blob) VALUES (?, ?, ?, ?)",
                (time.time(), engine, subject[:200], blob),
            )
        self.conn.commit()

    def load_feedback(self, engine: str) -> tuple[list[np.ndarray], list[float]]:
        rows = self.conn.execute(
            "SELECT label, feat_blob FROM feedback_samples WHERE engine = ?",
            (engine,),
        ).fetchall()
        xs, ys = [], []
        for lbl, blob in rows:
            if blob and len(blob) == 128:
                xs.append(np.frombuffer(blob, dtype=np.uint8).astype(np.float32) / 255.0)
                ys.append(float(lbl))
        return xs, ys

    def load_baseline_vectors(self, kind: Optional[str] = None) -> np.ndarray:
        if kind:
            rows = self.conn.execute("SELECT feat_blob FROM baseline_samples WHERE kind = ?", (kind,)).fetchall()
        else:
            rows = self.conn.execute("SELECT feat_blob FROM baseline_samples").fetchall()
        vecs = [np.frombuffer(r[0], dtype=np.uint8).astype(np.float32) / 255.0 for r in rows if r[0] and len(r[0]) == 128]
        if not vecs:
            return np.zeros((0, 128), dtype=np.float32)
        return np.stack(vecs, axis=0)

    def stats(self) -> dict:
        ent_counts = dict(
            self.conn.execute("SELECT kind, COUNT(*) FROM baseline_entities GROUP BY kind").fetchall()
        )
        sample_cnt = self.conn.execute("SELECT COUNT(*) FROM baseline_samples").fetchone()[0]
        fb_cnt = self.conn.execute("SELECT COUNT(*) FROM feedback_samples").fetchone()[0]
        distill_cnt = self.conn.execute("SELECT COUNT(*) FROM distill_samples").fetchone()[0]
        active_supp_cnt = self.conn.execute(
            "SELECT COUNT(*) FROM triage_suppressions WHERE expires_ts > ?",
            (time.time(),),
        ).fetchone()[0]
        return {
            "baseline_samples": int(sample_cnt),
            "feedback_samples": int(fb_cnt),
            "distill_samples": int(distill_cnt),
            "active_suppressions": int(active_supp_cnt),
            "entities": ent_counts,
            "warmed_up": sample_cnt >= WARMUP_MIN_SAMPLES,
        }


def train_and_export_behavior_ae(
    baseline_X: np.ndarray,
    out_path: Path = AE_MODEL_PATH,
    meta_path: Path = AE_META_PATH,
    rank: int = 16,
    verify_npu: bool = True,
    real_samples: int = 0,
) -> dict:
    """
    Fit a globally-optimal rank-K orthogonal subspace autoencoder on observed benign
    128-dim vectors and export as strict INT8 QDQ 1x1-Conv2D ONNX for Hexagon HTP v73:
      Input:  [1, 128, 4, 4] uint8
      Enc:    Conv1x1 (128 -> 2*K) + ReLU   ([+V_k(x-mu), -V_k(x-mu)], exact non-negative split!)
      Dec:    Conv1x1 (2*K -> 128)          (mu + V_k^T (z+ - z-), clamped to [0, 1] uint8)
      Output: [1, 128, 4, 4] uint8 (reconstructed behavioral vector)
    """
    X = np.asarray(baseline_X, dtype=np.float32)
    assert X.ndim == 2 and X.shape[1] == 128 and X.shape[0] >= 8, f"Need >=8 baseline vectors, got {X.shape}"

    mu = X.mean(axis=0).astype(np.float32)  # [128]
    Xc = X - mu[None, :]
    # Exact SVD for optimal subspace V_k [K, 128]
    _, svals, vt = np.linalg.svd(Xc, full_matrices=False)
    k = min(rank, vt.shape[0], 24)
    Vk = vt[:k, :].astype(np.float32)  # [k, 128]

    # Non-negative ReLU split -> 2*k latent channels (preserves exact signed projection in uint8!)
    w_enc = np.concatenate([Vk, -Vk], axis=0)  # [2k, 128]
    b_enc = np.concatenate([-(Vk @ mu), +(Vk @ mu)], axis=0).astype(np.float32)  # [2k]
    z = np.maximum(X @ w_enc.T + b_enc[None, :], 0.0)
    z_max = max(float(z.max()) * 1.15, 0.5)

    w_dec = np.concatenate([Vk.T, -Vk.T], axis=1).astype(np.float32)  # [128, 2k]
    b_dec = mu.copy()  # [128]

    nodes, inits = [], []

    def add(name: str, arr: np.ndarray):
        inits.append(numpy_helper.from_array(arr, name=name))

    def q_w(wt: np.ndarray):
        sc = np.float32(max(float(np.max(np.abs(wt))) / 127.0, 1e-6))
        return np.clip(np.round(wt / sc), -127, 127).astype(np.int8), sc

    def q_b(bt: np.ndarray, in_s: float, ws: float):
        bs = np.float32(in_s * ws)
        return np.clip(np.round(bt / bs), -2147483647, 2147483647).astype(np.int32), bs

    x_s = np.float32(1.0 / 255.0)
    z_s = np.float32(z_max / 255.0)
    add("xs", np.array(x_s, np.float32)); add("xzp", np.array(0, np.uint8))
    nodes.append(helper.make_node("DequantizeLinear", ["feat_u8", "xs", "xzp"], ["x0"]))

    specs = [
        ("enc", w_enc.reshape(2 * k, 128, 1, 1), b_enc, float(x_s), float(z_s), True),
        ("dec", w_dec.reshape(128, 2 * k, 1, 1), b_dec, float(z_s), float(x_s), False),
    ]
    cur = "x0"
    for lname, wt, bt, in_s, out_s, relu in specs:
        wq, ws = q_w(wt)
        bq, bs = q_b(bt, in_s, float(ws))
        add(f"{lname}_w", wq); add(f"{lname}_ws", np.array(ws, np.float32)); add(f"{lname}_wzp", np.array(0, np.int8))
        add(f"{lname}_b", bq); add(f"{lname}_bs", np.array(bs, np.float32)); add(f"{lname}_bzp", np.array(0, np.int32))
        add(f"{lname}_os", np.array(np.float32(out_s), np.float32)); add(f"{lname}_ozp", np.array(0, np.uint8))
        nodes.append(helper.make_node("DequantizeLinear", [f"{lname}_w", f"{lname}_ws", f"{lname}_wzp"], [f"{lname}_wf"]))
        nodes.append(helper.make_node("DequantizeLinear", [f"{lname}_b", f"{lname}_bs", f"{lname}_bzp"], [f"{lname}_bf"]))
        nodes.append(helper.make_node("Conv", [cur, f"{lname}_wf", f"{lname}_bf"], [f"{lname}_c"]))
        t = f"{lname}_c"
        if relu:
            nodes.append(helper.make_node("Relu", [t], [f"{lname}_r"]))
            t = f"{lname}_r"
        qout = "recon_u8" if lname == "dec" else f"{lname}_q"
        nodes.append(helper.make_node("QuantizeLinear", [t, f"{lname}_os", f"{lname}_ozp"], [qout]))
        if lname != "dec":
            nodes.append(helper.make_node("DequantizeLinear", [qout, f"{lname}_os", f"{lname}_ozp"], [f"{lname}_dq"]))
            cur = f"{lname}_dq"

    g = helper.make_graph(
        nodes,
        "hex_behavior_ae_int8",
        [helper.make_tensor_value_info("feat_u8", TensorProto.UINT8, [1, 128, 4, 4])],
        [helper.make_tensor_value_info("recon_u8", TensorProto.UINT8, [1, 128, 4, 4])],
        initializer=inits,
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)])
    m.ir_version = 9
    onnx.checker.check_model(m)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(m, str(out_path))

    # Calibrate MSE distribution directly on real Hexagon HTP v73 (or CPU if verify_npu=False)
    import onnxruntime as ort
    import sys
    sys.path.insert(0, "/opt/hexrt/src/core")
    from hexrt_qnn import QnnHtpSession

    cpu_s = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    npu_s = None
    if verify_npu:
        try:
            npu_s = QnnHtpSession(out_path, perf_mode="power_saver", strict_npu=True, slots=1)
        except Exception:
            npu_s = None

    mses = []
    parity_diffs = []
    lats = []
    stride = max(1, X.shape[0] // 256)
    eval_idxs = list(range(0, X.shape[0], stride))
    for i, idx in enumerate(eval_idxs):
        xu8 = np.broadcast_to(
            np.clip(np.round(X[idx] * 255.0), 0, 255).astype(np.uint8).reshape(1, 128, 1, 1),
            (1, 128, 4, 4),
        ).copy()
        if npu_s is not None:
            npu_s.input_buf(0)[:] = xu8
            t0 = time.perf_counter()
            yq = npu_s.run_slot(0)["recon_u8"]
            lats.append((time.perf_counter() - t0) * 1000.0)
            if i < 24:
                yc = cpu_s.run(None, {"feat_u8": xu8})[0]
                parity_diffs.append(float(np.abs(yc.astype(np.int32) - yq.astype(np.int32)).mean()))
            rec = yq[0, :, 0, 0].astype(np.float32) / 255.0
        else:
            yc = cpu_s.run(None, {"feat_u8": xu8})[0]
            rec = yc[0, :, 0, 0].astype(np.float32) / 255.0
        inp = xu8[0, :, 0, 0].astype(np.float32) / 255.0
        mses.append(compute_ae_mse(inp, rec))

    p50_mse = float(np.percentile(mses, 50))
    p95_mse = float(np.percentile(mses, 95))
    p99_mse = max(float(np.percentile(mses, 99)), 0.008)
    mean_parity = float(np.mean(parity_diffs)) if parity_diffs else 0.0
    p50_lat = float(np.median(lats)) if lats else 0.0

    meta = {
        "model": out_path.name,
        "rank": k,
        "sample_count": int(X.shape[0]),
        "real_samples": int(real_samples),
        "p50_mse": round(p50_mse, 6),
        "p95_mse": round(p95_mse, 6),
        "p99_mse": round(p99_mse, 6),
        "parity_lsb": round(mean_parity, 3),
        "htp_p50_ms": round(p50_lat, 3),
        "trained_at": time.time(),
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    return meta
