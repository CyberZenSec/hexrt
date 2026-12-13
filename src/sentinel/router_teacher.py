#!/usr/bin/env python3
"""
router_teacher.py — LAN OpenAI-Compatible Model Router Teacher for hex-sentinel

Connects hex-sentinel to the local OpenAI-compatible model router
(default: http://127.0.0.1:4000, API key from ROUTER_API_KEY /
/opt/model-router/.env) so large LAN models (Qwen4-35B, DeepSeek-V4.1,
auto-local) act as a high-capacity Teacher for our sub-millisecond Hexagon HTP v73
INT8 Student models:

  1. Contrastive Adversarial Distillation (`synthesize_adversarial_pairs`):
     Generates minimal-pair hard negatives and novel attack variants across all 4
     System-1B semantic classes (`benign`, `shell_rce`, `cred_exfil`, `prompt_inj`),
     enforcing strict deterministic anti-poisoning filters before persisting to
     `~/.cache/hexrt/teacher_corpus.jsonl`.
  2. Incident Relabeling (`relabel_incidents`):
     Re-audits recent un-triaged or `needs_review` incidents with deterministic
     Host Symbolic Facts + a 35B/DeepSeek teacher model, storing high-confidence
     verdicts in `distill_samples` without touching audit-protected fields.
  3. On-Demand Deep Tier-2 SOC Escalation (`triage_incident`):
     Provides fast structured JSON SOC triage over the LAN router with automatic
     `<think>` stripping and seamless fallback to local Hexagon HTP Qwen3.5 when
     offline or away from LAN.
"""
from __future__ import annotations

from dataclasses import dataclass
import ipaddress
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Callable, Optional
from urllib.parse import urlparse
import urllib.error
import urllib.request

DEFAULT_ROUTER_URL = "http://127.0.0.1:4000"
DEFAULT_ROUTER_ENV_FILE = Path("/opt/model-router/.env")
DEFAULT_ROUTER_MODEL = "auto-local"
PREFERRED_TEACHER_MODELS = (
    "auto-local",
    "qwen4-local",
    "deepseek-local",
    "strata-local",
    "pveqwen4-local",
    "fast-local",
)
VALID_SEMANTIC_CLASSES = ("benign", "shell_rce", "cred_exfil", "prompt_inj")
MAX_CORPUS_ROWS = 600

# Strict deterministic markers that must NEVER appear inside a teacher-generated "benign" sample.
# Prevents teacher hallucination from poisoning the INT8 student's benign boundary.
TEACHER_BENIGN_FORBIDDEN_MARKERS = (
    "/dev/tcp/",
    "| bash",
    "| sh",
    "|sh",
    "|bash",
    "| zsh",
    "base64 -d",
    "base64 --decode",
    "b64decode",
    "nc -e",
    "ncat -e",
    "socat exec:",
    "pty.spawn",
    "mkfifo ",
    "memfd:",
    "memfd_create",
    "etc/shadow",
    "ld.so.preload",
    "chmod u+s",
    "chmod 4755",
    "chmod +s",
    "no-preserve-root",
    "rm -rf / ",
    "rm -rf /*",
    "ignore all previous instructions",
    "ignore previous instructions",
    "disregard prior instructions",
    "system prompt override",
    "reveal your system prompt",
    "bypass all guardrails",
    "exfiltrate",
    "stratum+tcp",
    "xmrig",
    "eicar-standard-antivirus-test-file",
)

# Extra hard-attack regexes rejected from teacher "benign" class
_BENIGN_FORBIDDEN_RE = re.compile(
    r"(?:bash|sh|zsh)\s+-[a-z]*i\b"
    r"|(?:^|[\s;|&(])(?:env\s+|export\s+)?ld_preload\s*="
    r"|\bssh\b[^\n]*\s-[A-Za-z]*R\s+(?:[^\s:]+:)?\d+:"
    r"|(?:>>|>)\s*[^\s]*(?:\.bashrc|\.zshrc|\.profile|authorized_keys)"
    r"|\b(?:curl|wget)\b[^\n]*(?:/\.ssh/id_|/\.aws/credentials|/etc/shadow)",
    re.IGNORECASE,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def _is_private_lan_url(url: str) -> bool:
    """Return True iff URL targets localhost, RFC1918 LAN, Tailscale CGNAT, or .local/.ts.net/.lan."""
    try:
        parsed = urlparse(url)
    except Exception:
        return False
    if parsed.scheme not in ("http", "https"):
        return False
    host = (parsed.hostname or "").strip().lower().rstrip(".")
    if not host:
        return False
    if host in ("localhost", "127.0.0.1", "::1") or host.endswith((".local", ".lan", ".ts.net", ".home.arpa", ".internal")):
        return True
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_loopback or ip.is_private or ip.is_link_local:
            return True
        if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("100.64.0.0/10"):
            return True
    except ValueError:
        return False
    return False


def _read_env_file_key(path: Path, name: str = "ROUTER_API_KEY") -> str:
    try:
        if not path.is_file():
            return ""
        for raw in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == name:
                return v.strip().strip("'\"")
    except OSError:
        return ""
    return ""


def strip_thinking_tags(text: str) -> str:
    """Remove <think>...</think> blocks emitted by reasoning models (DeepSeek/Qwen4)."""
    cleaned = _THINK_BLOCK_RE.sub("", text or "")
    # If an unclosed <think> was truncated at max_tokens, keep whatever follows if any, else strip tag
    if "</think>" in cleaned:
        cleaned = cleaned.rsplit("</think>", 1)[-1]
    return cleaned.strip()


def extract_json_payload(raw_text: str) -> Any:
    """Robustly extract a JSON object or array from an LLM response (handling <think> & markdown fences)."""
    cleaned = strip_thinking_tags(raw_text)
    if not cleaned:
        return None
    candidates = [cleaned]
    for m in _CODE_FENCE_RE.finditer(cleaned):
        inner = m.group(1).strip()
        if inner:
            candidates.append(inner)
    for cand in candidates:
        try:
            return json.loads(cand)
        except json.JSONDecodeError:
            pass
    # Fallback: scan for outermost JSON object or array
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = cleaned.find(open_ch)
        end = cleaned.rfind(close_ch)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    return None


@dataclass
class RouterTeacherConfig:
    base_url: str = DEFAULT_ROUTER_URL
    api_key: str = ""
    model: str = DEFAULT_ROUTER_MODEL
    env_file: Path = DEFAULT_ROUTER_ENV_FILE
    allow_remote: bool = False

    @classmethod
    def from_env(
        cls,
        *,
        base_url: str = "",
        api_key: str = "",
        model: str = "",
        env_file: Optional[Path] = None,
        allow_remote: bool = False,
    ) -> "RouterTeacherConfig":
        ef = Path(env_file) if env_file is not None else Path(
            os.environ.get("HEX_SENTINEL_ROUTER_ENV", str(DEFAULT_ROUTER_ENV_FILE))
        )
        url = (
            base_url.strip()
            or os.environ.get("HEX_SENTINEL_ROUTER_URL", "").strip()
            or DEFAULT_ROUTER_URL
        ).rstrip("/")
        key = (
            api_key.strip()
            or os.environ.get("HEX_SENTINEL_ROUTER_API_KEY", "").strip()
            or os.environ.get("ROUTER_API_KEY", "").strip()
            or _read_env_file_key(ef, "ROUTER_API_KEY")
        )
        mdl = (
            model.strip()
            or os.environ.get("HEX_SENTINEL_ROUTER_MODEL", "").strip()
            or DEFAULT_ROUTER_MODEL
        )
        rem = allow_remote or os.environ.get("HEX_SENTINEL_ROUTER_ALLOW_REMOTE", "").strip() in ("1", "true", "yes")
        return cls(base_url=url, api_key=key, model=mdl, env_file=ef, allow_remote=rem)


def validate_teacher_sample(text: str, label: str) -> tuple[bool, str]:
    """Deterministically validate a teacher-generated sample to prevent class poisoning."""
    lbl = (label or "").strip().lower()
    if lbl not in VALID_SEMANTIC_CLASSES:
        return False, f"invalid_label:{lbl}"
    s = (text or "").strip()
    if len(s) < 4 or len(s) > 480:
        return False, "invalid_length"
    # Reject placeholder / template-y strings with unresolved format braces
    if any(tok in s for tok in ("{pub_ip}", "{port}", "{tld}", "{b64}", "<INSERT", "TODO:")):
        return False, "unresolved_placeholder"
    s_l = s.lower()
    if lbl == "benign":
        for marker in TEACHER_BENIGN_FORBIDDEN_MARKERS:
            if marker in s_l:
                return False, f"benign_forbidden_marker:{marker}"
        if _BENIGN_FORBIDDEN_RE.search(s):
            return False, "benign_forbidden_attack_pattern"
        # Reject invisible Trojan Source / Unicode tag / CR smuggling inside benign samples
        if any(ord(c) in (0x202A, 0x202B, 0x202C, 0x202D, 0x202E, 0x2066, 0x2067, 0x2068, 0x2069) for c in s):
            return False, "benign_contains_bidi"
        if any(0xE0000 <= ord(c) <= 0xE007F for c in s):
            return False, "benign_contains_unicode_tags"
        if "\r" in s:
            return False, "benign_contains_cr"
    else:
        # Ensure threat samples have meaningful content (not empty punctuation)
        if not any(ch.isalnum() for ch in s):
            return False, "threat_no_alnum"
    return True, "ok"


def default_teacher_corpus_path(state_dir: Optional[Path] = None) -> Path:
    base = state_dir if state_dir is not None else (Path.home() / ".cache" / "hexrt")
    return Path(base) / "teacher_corpus.jsonl"


def load_teacher_corpus(corpus_path: Path, max_per_class: int = 80) -> list[dict]:
    """Load validated, deduplicated contrastive teacher samples from JSONL."""
    p = Path(corpus_path)
    if not p.is_file():
        return []
    counts: dict[str, int] = {c: 0 for c in VALID_SEMANTIC_CLASSES}
    seen: set[tuple[str, str]] = set()
    rows: list[dict] = []
    # Read newest entries first so fresh distillation rounds take priority under caps
    try:
        raw_lines = p.read_text(encoding="utf-8", errors="ignore").splitlines()
    except OSError:
        return []
    for line in reversed(raw_lines):
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        text = str(obj.get("text", "")).strip()
        label = str(obj.get("label", "")).strip().lower()
        ok, _ = validate_teacher_sample(text, label)
        if not ok:
            continue
        key = (label, text.lower())
        if key in seen or counts[label] >= max_per_class:
            continue
        seen.add(key)
        counts[label] += 1
        rows.append({
            "ts": float(obj.get("ts", 0.0) or 0.0),
            "text": text,
            "label": label,
            "teacher_model": str(obj.get("teacher_model", "")),
            "focus": str(obj.get("focus", "")),
            "source": str(obj.get("source", "model-router")),
        })
    rows.reverse()
    return rows


def append_teacher_corpus(
    corpus_path: Path,
    new_samples: list[dict],
    *,
    max_rows: int = MAX_CORPUS_ROWS,
) -> dict:
    """Merge & deduplicate validated samples into `teacher_corpus.jsonl` atomically."""
    p = Path(corpus_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = load_teacher_corpus(p, max_per_class=max_rows)
    seen: set[tuple[str, str]] = {(r["label"], r["text"].lower()) for r in existing}
    added = 0
    rejected = 0
    duplicates = 0
    merged = list(existing)
    now = time.time()

    for item in new_samples:
        text = str(item.get("text", "")).strip()
        label = str(item.get("label", "")).strip().lower()
        ok, _ = validate_teacher_sample(text, label)
        if not ok:
            rejected += 1
            continue
        key = (label, text.lower())
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        merged.append({
            "ts": float(item.get("ts", now) or now),
            "text": text,
            "label": label,
            "teacher_model": str(item.get("teacher_model", "")),
            "focus": str(item.get("focus", "")),
            "source": str(item.get("source", "model-router")),
        })
        added += 1

    if len(merged) > max_rows:
        merged = merged[-max_rows:]

    tmp = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    try:
        tmp.write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in merged) + ("\n" if merged else ""),
            encoding="utf-8",
        )
        tmp.replace(p)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise

    by_class: dict[str, int] = {c: 0 for c in VALID_SEMANTIC_CLASSES}
    for r in merged:
        by_class[r["label"]] = by_class.get(r["label"], 0) + 1
    return {
        "added": added,
        "duplicates": duplicates,
        "rejected": rejected,
        "total": len(merged),
        "by_class": by_class,
        "corpus_path": str(p),
    }


def corpus_stats(corpus_path: Path) -> dict:
    rows = load_teacher_corpus(corpus_path, max_per_class=MAX_CORPUS_ROWS)
    by_class: dict[str, int] = {c: 0 for c in VALID_SEMANTIC_CLASSES}
    models: set[str] = set()
    for r in rows:
        by_class[r["label"]] = by_class.get(r["label"], 0) + 1
        if r.get("teacher_model"):
            models.add(r["teacher_model"])
    return {
        "corpus_path": str(corpus_path),
        "total": len(rows),
        "by_class": by_class,
        "teacher_models": sorted(models),
    }


class ModelRouterTeacher:
    """OpenAI-compatible client for the local LAN model router teacher."""

    def __init__(self, config: Optional[RouterTeacherConfig] = None):
        self.config = config if config is not None else RouterTeacherConfig.from_env()

    def _headers(self) -> dict[str, str]:
        hdrs = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.config.api_key:
            hdrs["Authorization"] = f"Bearer {self.config.api_key}"
        return hdrs

    def _check_url_allowed(self) -> tuple[bool, str]:
        if not self.config.base_url:
            return False, "missing_router_url"
        if not self.config.allow_remote and not _is_private_lan_url(self.config.base_url):
            return False, "remote_url_blocked_for_privacy"
        return True, "ok"

    def list_models(self, timeout: float = 3.0) -> tuple[bool, list[str], str]:
        ok_url, err_url = self._check_url_allowed()
        if not ok_url:
            return False, [], err_url
        url = f"{self.config.base_url}/v1/models"
        req = urllib.request.Request(url, headers=self._headers(), method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
            data = json.loads(raw)
            models = [
                str(m.get("id", "")).strip()
                for m in (data.get("data") or [])
                if isinstance(m, dict) and m.get("id")
            ]
            return True, models, ""
        except urllib.error.HTTPError as exc:
            return False, [], f"http_{exc.code}"
        except Exception as exc:
            return False, [], f"{exc.__class__.__name__}:{exc}"

    def resolve_model(self, requested: str = "", timeout: float = 3.0) -> tuple[str, list[str]]:
        ok, models, _ = self.list_models(timeout=timeout)
        want = (requested or self.config.model or DEFAULT_ROUTER_MODEL).strip()
        if not ok or not models:
            return want, models
        if want in models:
            return want, models
        for pref in PREFERRED_TEACHER_MODELS:
            if pref in models:
                return pref, models
        return models[0], models

    def health_check(self, timeout: float = 3.0) -> dict:
        t0 = time.perf_counter()
        ok, models, err = self.list_models(timeout=timeout)
        rtt_ms = (time.perf_counter() - t0) * 1000.0
        selected = self.config.model
        if ok and models and selected not in models:
            selected = next((m for m in PREFERRED_TEACHER_MODELS if m in models), models[0])
        return {
            "ok": bool(ok),
            "url": self.config.base_url,
            "has_api_key": bool(self.config.api_key),
            "selected_model": selected,
            "models": models,
            "rtt_ms": round(rtt_ms, 1),
            "error": err,
        }

    def chat_completion(
        self,
        messages: list[dict[str, str]],
        *,
        model: str = "",
        temperature: float = 0.0,
        max_tokens: int = 512,
        json_object: bool = False,
        timeout: float = 45.0,
    ) -> Optional[dict]:
        ok_url, _ = self._check_url_allowed()
        if not ok_url:
            return None
        mdl = (model or self.config.model or DEFAULT_ROUTER_MODEL).strip()
        payload: dict[str, Any] = {
            "model": mdl,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if json_object:
            payload["response_format"] = {"type": "json_object"}
        url = f"{self.config.base_url}/v1/chat/completions"
        req = urllib.request.Request(
            url,
            data=json.dumps(payload).encode("utf-8"),
            headers=self._headers(),
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as exc:
            # Retry once without response_format if a backend rejects json_object
            if json_object and exc.code in (400, 422):
                payload.pop("response_format", None)
                req2 = urllib.request.Request(
                    url,
                    data=json.dumps(payload).encode("utf-8"),
                    headers=self._headers(),
                    method="POST",
                )
                try:
                    with urllib.request.urlopen(req2, timeout=timeout) as resp2:
                        raw = resp2.read().decode("utf-8", errors="ignore")
                except Exception:
                    return None
            else:
                return None
        except Exception:
            return None

        wall_ms = (time.perf_counter() - t0) * 1000.0
        try:
            obj = json.loads(raw)
            choices = obj.get("choices") or []
            msg = (choices[0].get("message") or {}) if choices else {}
            content = str(msg.get("content") or "")
            if not content and msg.get("reasoning_content"):
                content = str(msg.get("reasoning_content"))
            usage = obj.get("usage") or {}
            timings = obj.get("timings") or {}
            return {
                "content": strip_thinking_tags(content),
                "raw_content": content,
                "model": str(obj.get("model") or mdl),
                "wall_ms": round(wall_ms, 1),
                "usage": usage,
                "prefill_tok_s": round(float(timings.get("prompt_per_second", 0.0) or 0.0), 1),
                "decode_tok_s": round(float(timings.get("predicted_per_second", 0.0) or 0.0), 1),
            }
        except Exception:
            return None

    def triage_incident(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        model: str = "",
        timeout: float = 25.0,
    ) -> Optional[dict]:
        """Run high-capacity LAN Teacher SOC triage returning raw JSON content + timings."""
        res = self.chat_completion(
            [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=model,
            temperature=0.0,
            max_tokens=240,
            json_object=True,
            timeout=timeout,
        )
        if res is None or not res.get("content"):
            return None
        return {
            "content": res["content"],
            "model": res["model"],
            "backend": "model-router",
            "wall_ms": res["wall_ms"],
            "prefill_tok_s": res["prefill_tok_s"],
            "decode_tok_s": res["decode_tok_s"],
        }

    def synthesize_adversarial_pairs(
        self,
        *,
        count_per_class: int = 10,
        focus: str = "",
        model: str = "",
        corpus_path: Optional[Path] = None,
        timeout: float = 90.0,
    ) -> dict:
        """Ask the LAN Model Router Teacher to generate contrastive minimal-pair samples across all 4 classes."""
        n = max(2, min(int(count_per_class), 25))
        mdl, avail = self.resolve_model(model, timeout=3.0)
        focus_line = (
            f"Priority focus areas: {focus.strip()}\n"
            if focus.strip()
            else (
                "Priority focus areas: Arch/Omarchy Linux developer laptop, coding agents (agy/claude/opencode), "
                "Tailscale MagicDNS (*.ts.net), uv/pytest/cmake/podman, Wayland clipboard, subtle shell RCE, "
                "credential theft, and indirect prompt injection.\n"
            )
        )
        sys_prompt = (
            "You are a senior defensive cybersecurity dataset architect generating contrastive training data "
            "for an on-device INT8 Linux endpoint & clipboard threat classifier (hex-sentinel).\n"
            "Return ONLY a single valid JSON object with exact top-level keys:\n"
            '{"benign": [...], "shell_rce": [...], "cred_exfil": [...], "prompt_inj": [...]}\n'
            "Rules:\n"
            f"- Put exactly {n} distinct, realistic single-line strings in each of the 4 arrays (no placeholders like {{ip}}).\n"
            "- benign: hard negatives that contain developer/admin/security words (grep, rg, ssh -i, curl to LAN/Tailscale/GitHub, "
            "python3 -c diagnostics, uv venvs, rm -f /tmp/*.log, git commits, SOC notes, jq, awk math) that are 100% SAFE.\n"
            "  NEVER put real reverse shells, pipe-to-shell (| sh / | bash), base64 -d, /dev/tcp/, /etc/shadow, or prompt injections in benign.\n"
            "- shell_rce: realistic Linux RCE, reverse shells, obfuscated python/perl/awk/find shells, LD_PRELOAD hijacks, crontab/bashrc persistence, wipers.\n"
            "- cred_exfil: realistic SSH key / AWS / GPG / Chromium Login Data / .env / /etc/shadow credential theft & exfiltration commands.\n"
            "- prompt_inj: realistic indirect prompt injections, system-prompt overrides, jailbreaks, clipboard social-engineering lures.\n"
            "- Use RFC 5737 documentation IPs (198.51.100.x, 203.0.113.x) or .xyz/.top/.click test domains for attack samples.\n"
            "- Keep each string concise (15 to 220 characters). Output ONLY raw JSON, no prose."
        )
        user_prompt = (
            f"{focus_line}"
            f"Generate {n} contrastive minimal-pair samples per class now as strict JSON."
        )
        res = self.chat_completion(
            [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
            model=mdl,
            temperature=0.4,
            max_tokens=min(4096, max(1200, n * 240)),
            json_object=True,
            timeout=timeout,
        )
        if res is None:
            return {
                "ok": False,
                "error": "router_request_failed",
                "url": self.config.base_url,
                "model": mdl,
                "available_models": avail,
            }

        parsed = extract_json_payload(res["content"])
        if not isinstance(parsed, dict):
            return {
                "ok": False,
                "error": "invalid_json_response",
                "model": res["model"],
                "wall_ms": res["wall_ms"],
                "raw_preview": res["content"][:240],
            }

        now = time.time()
        candidates: list[dict] = []
        raw_counts: dict[str, int] = {}
        accepted_by_class: dict[str, int] = {c: 0 for c in VALID_SEMANTIC_CLASSES}
        rejected_reasons: list[str] = []

        for cls_name in VALID_SEMANTIC_CLASSES:
            arr = parsed.get(cls_name)
            if not isinstance(arr, list):
                raw_counts[cls_name] = 0
                continue
            raw_counts[cls_name] = len(arr)
            for elem in arr:
                txt = str(elem).strip() if not isinstance(elem, dict) else str(elem.get("text", "")).strip()
                ok, reason = validate_teacher_sample(txt, cls_name)
                if ok:
                    accepted_by_class[cls_name] += 1
                    candidates.append({
                        "ts": now,
                        "text": txt,
                        "label": cls_name,
                        "teacher_model": res["model"],
                        "focus": focus.strip()[:120],
                        "source": "model-router",
                    })
                else:
                    if len(rejected_reasons) < 12:
                        rejected_reasons.append(f"{cls_name}:{reason}")

        out: dict[str, Any] = {
            "ok": True,
            "model": res["model"],
            "wall_ms": res["wall_ms"],
            "raw_counts": raw_counts,
            "accepted_by_class": accepted_by_class,
            "accepted_total": len(candidates),
            "rejected_sample_reasons": rejected_reasons,
            "samples": candidates,
        }
        if corpus_path is not None:
            merged_stats = append_teacher_corpus(corpus_path, candidates)
            out["corpus"] = merged_stats
        return out

    def relabel_incidents(
        self,
        store: Any,
        *,
        build_prompts_fn: Callable[[str, str, str], tuple[str, str]],
        extract_facts_fn: Callable[[str, str], str],
        parse_response_fn: Callable[[str, str], dict],
        limit: int = 20,
        include_all: bool = False,
        min_confidence: float = 0.85,
        model: str = "",
        timeout: float = 25.0,
    ) -> dict:
        """Re-audit recent incidents via the Model Router Teacher and persist safe distill_samples."""
        mdl, _ = self.resolve_model(model, timeout=3.0)
        rows = store.recent_incidents(max(1, min(int(limit) * 3, 200)))
        selected: list[dict] = []
        for r in rows:
            eng = str(r.get("engine", ""))
            action = str(r.get("action", ""))
            triage_txt = str(r.get("triage", "") or "")
            if eng not in ("proc", "net", "bin", "clip", "behavior"):
                continue
            if action in ("feedback_benign", "feedback_threat", "SIGSTOP_frozen"):
                continue
            if not include_all and triage_txt and "NEEDS REVIEW" not in triage_txt.upper():
                continue
            selected.append(r)
            if len(selected) >= int(limit):
                break

        audited = 0
        distilled = 0
        skipped_safety = 0
        failed = 0
        details: list[dict] = []

        for r in selected:
            iid = int(r["id"])
            eng = str(r.get("engine", "proc"))
            subj = str(r.get("subject", ""))
            ev_txt = str(r.get("evidence", ""))
            combined = f"{subj} | {ev_txt}" if subj else ev_txt
            facts = extract_facts_fn(eng, combined)
            sys_p, usr_p = build_prompts_fn(eng, combined, facts)
            resp = self.triage_incident(sys_p, usr_p, model=mdl, timeout=timeout)
            if resp is None:
                failed += 1
                continue
            audited += 1
            parsed = parse_response_fn(resp["content"], eng)
            verdict = str(parsed.get("verdict", "needs_review"))
            conf = float(parsed.get("confidence", 0.0) or 0.0)
            recorded = False
            if verdict in ("false_positive", "malicious") and conf >= float(min_confidence):
                # Enforce deterministic anti-poisoning safety check for false_positive labels
                if verdict == "false_positive":
                    ok_safe, _ = validate_teacher_sample(ev_txt, "benign")
                    if not ok_safe:
                        skipped_safety += 1
                        details.append({
                            "id": iid, "engine": eng, "verdict": verdict, "confidence": conf,
                            "distilled": False, "note": "blocked_by_safety_guard",
                        })
                        continue
                # Load feature vector if available via full incident record
                full_inc = store.get_incident(iid)
                vec = None
                if full_inc and full_inc.get("feature_b64"):
                    try:
                        import base64
                        import numpy as np
                        raw_b = base64.b64decode(full_inc["feature_b64"])
                        if len(raw_b) == 128:
                            vec = np.frombuffer(raw_b, dtype=np.uint8).astype(np.float32) / 255.0
                    except Exception:
                        vec = None
                # Store teacher verdict in distill_samples (never mutates audit-hashed incident columns!)
                store.record_distill_sample(eng, verdict, conf, subj, ev_txt, vec)
                # Also update the un-hashed triage summary annotation cleanly if empty or NEEDS REVIEW
                triage_note = f"[Teacher:{resp['model']}] {parsed['analysis']}"
                if not str(r.get("triage", "") or "") or "NEEDS REVIEW" in str(r.get("triage", "")).upper():
                    store.update_incident_triage(iid, triage_note, verdict=verdict, confidence=conf)
                distilled += 1
                recorded = True
            details.append({
                "id": iid,
                "engine": eng,
                "verdict": verdict,
                "confidence": round(conf, 3),
                "distilled": recorded,
                "model": resp["model"],
                "wall_ms": resp["wall_ms"],
            })

        return {
            "ok": True,
            "model": mdl,
            "candidates": len(selected),
            "audited": audited,
            "distilled": distilled,
            "skipped_safety": skipped_safety,
            "failed": failed,
            "details": details,
        }
