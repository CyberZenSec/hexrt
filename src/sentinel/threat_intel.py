#!/usr/bin/env python3
"""
threat_intel.py — 100% Offline-at-Runtime Local Threat-Intelligence Cache for hex-sentinel.

Stores curated + synced benign/malicious domain, IP, and SHA-256 hash indicators in SQLite
(~/.cache/hexrt/threat_intel.sqlite by default) and keeps O(1) in-memory sets for zero-SQL
runtime lookups (<10 MB RAM even with Tranco top 50,000 loaded).
"""
from __future__ import annotations

import csv
import io
import ipaddress
import re
import sqlite3
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

DEFAULT_INTEL_DB = Path.home() / ".cache" / "hexrt" / "threat_intel.sqlite"

FEODO_FEED_URL = "https://feodotracker.abuse.ch/downloads/ipblocklist_recommended.txt"
# Legacy abuse.ch keyless URLhaus /downloads/* endpoints returned HTTP 410 Gone
# starting 2026-10-21 (now requiring an Auth-Key). Use the continuously updated,
# unauthenticated malware-filter/urlhaus-filter online blocklist compiled every
# 12h directly from https://urlhaus.abuse.ch/api/, with a GitHub Pages mirror fallback.
URLHAUS_FEED_URL = "https://malware-filter.gitlab.io/malware-filter/urlhaus-filter-domains-online.txt"
URLHAUS_FALLBACK_URLS: tuple[str, ...] = (
    "https://curbengh.github.io/malware-filter/urlhaus-filter-domains-online.txt",
)
TRANCO_FEED_URL = "https://tranco-list.eu/top-1m.csv.zip"

TRANCO_MAX_DOMAINS = 50_000
URLHAUS_BENIGN_TOP_RANK_GUARD = 1_000
MAX_FEED_BYTES = 32 * 1024 * 1024  # 32 MiB safety cap per feed

# Strict shared-hosting, major-CDN, file-sharing, paste & package-registry exclusion
# list so URLhaus URLs hosted on shared platforms NEVER poison malicious_domains.
URLHAUS_EXCLUDED_DOMAINS: frozenset[str] = frozenset({
    # Code hosting, VCS & package ecosystems
    "github.com", "raw.githubusercontent.com", "githubusercontent.com", "github.io", "ghcr.io",
    "gitlab.com", "gitlab.io", "bitbucket.org", "codeberg.org", "sourceforge.net",
    "pypi.org", "pythonhosted.org", "npmjs.org", "npmjs.com", "crates.io", "rubygems.org",
    "docker.com", "docker.io", "quay.io", "huggingface.co", "hf.co",
    # Cloud productivity, storage & file sharing
    "google.com", "drive.google.com", "docs.google.com", "sites.google.com",
    "googleapis.com", "storage.googleapis.com", "firebasestorage.googleapis.com",
    "googleusercontent.com", "firebaseapp.com",
    "dropbox.com", "dropboxusercontent.com", "box.com",
    "onedrive.live.com", "live.com", "sharepoint.com", "microsoft.com",
    "blob.core.windows.net", "windows.net", "azureedge.net",
    "icloud.com", "apple.com",
    "mediafire.com", "mega.nz", "mega.io", "wetransfer.com", "catbox.moe",
    "gofile.io", "pixeldrain.com", "anonfiles.com", "sendspace.com", "transfer.sh",
    "archive.org",
    # Major CDNs, PaaS & object storage
    "amazonaws.com", "cloudfront.net", "cloudflare.com", "cloudflare-ipfs.com",
    "r2.dev", "r2.cloudflarestorage.com", "workers.dev", "pages.dev",
    "jsdelivr.net", "unpkg.com", "cdnjs.com",
    "fastly.net", "fastly.com", "akamaized.net", "akamaihd.net", "akamai.net",
    "vercel.app", "vercel-storage.com", "netlify.app", "herokuapp.com",
    "render.com", "fly.dev", "supabase.co",
    "aliyuncs.com", "myqcloud.com", "backblazeb2.com", "digitaloceanspaces.com",
    # Chat, social, paste & publishing platforms
    "discord.com", "discordapp.com", "discordapp.net", "cdn.discordapp.com", "discord.gg",
    "telegram.org", "t.me", "slack.com", "notion.so", "trello.com", "atlassian.net",
    "canva.com", "figma.com",
    "pastebin.com", "hastebin.com", "ghostbin.com", "rentry.co", "paste.ee", "dpaste.org",
    "wordpress.com", "blogspot.com", "wixsite.com", "weebly.com", "shopify.com", "squarespace.com",
    "youtube.com", "facebook.com", "twitter.com", "x.com", "reddit.com",
    "linkedin.com", "instagram.com", "tiktok.com", "twitch.tv", "vimeo.com",
})

# Well-known public DNS resolvers that untrusted external IP feeds must never block
_BENIGN_PUBLIC_RESOLVER_IPS: frozenset[str] = frozenset({
    "1.1.1.1", "1.0.0.1",
    "8.8.8.8", "8.8.4.4",
    "9.9.9.9", "149.112.112.112",
    "208.67.222.222", "208.67.220.220",
    "2606:4700:4700::1111", "2606:4700:4700::1001",
    "2001:4860:4860::8888", "2001:4860:4860::8844",
})

_DOMAIN_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9_-]{0,61}[a-z0-9])?$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Multi-label public suffixes that must never act as a standalone parent match
_PUBLIC_SUFFIX_2LD = frozenset({
    "co.uk", "org.uk", "ac.uk", "gov.uk", "me.uk", "net.uk",
    "com.au", "net.au", "org.au", "edu.au", "gov.au",
    "co.kr", "or.kr", "ne.kr", "go.kr", "ac.kr",
    "co.jp", "or.jp", "ne.jp", "go.jp", "ac.jp",
    "com.br", "net.br", "org.br", "gov.br",
    "com.cn", "net.cn", "org.cn", "gov.cn",
    "com.tw", "com.hk", "com.sg", "com.mx", "co.nz", "co.za", "co.in",
    "in-addr.arpa", "ip6.arpa",
})

_NON_ROUTABLE_FEED_NETS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("100.64.0.0/10"),
    ipaddress.ip_network("fc00::/7"),
)

# Built-in curated benign dev / cloud / CDN / Linux / desktop / AI domains (~200 entries)
# Loaded automatically on init so offline operation works out of the box with low FP noise.
SEED_BENIGN_DOMAINS: tuple[str, ...] = (
    # Core developer, VCS & package ecosystems
    "github.com", "githubusercontent.com", "github.io", "githubassets.com", "ghcr.io",
    "gitlab.com", "gitlab.io", "bitbucket.org", "codeberg.org", "sr.ht",
    "archlinux.org", "pkgbuild.com", "omarchy.org", "manjaro.org",
    "debian.org", "ubuntu.com", "canonical.com", "fedoraproject.org", "redhat.com",
    "gentoo.org", "nixos.org", "opensuse.org", "suse.com", "alpine-linux.org", "alpinelinux.org",
    "kernel.org", "linux.org", "gnu.org", "freedesktop.org", "gnome.org", "kde.org",
    "hyprland.org", "qt.io", "llvm.org", "cmake.org", "mesonbuild.com", "flathub.org", "snapcraft.io",
    "pypi.org", "pythonhosted.org", "python.org", "anaconda.org", "conda-forge.org",
    "npmjs.org", "npmjs.com", "yarnpkg.com", "pnpm.io", "nodejs.org", "bun.sh", "deno.land", "deno.com",
    "crates.io", "rust-lang.org", "docs.rs", "golang.org", "go.dev",
    "rubygems.org", "packagist.org", "maven.org", "mvnrepository.com", "nuget.org",
    "hex.pm", "pub.dev", "cpan.org", "ctan.org", "brew.sh",
    "docker.com", "docker.io", "quay.io", "k8s.io", "kubernetes.io",
    "stackoverflow.com", "stackexchange.com", "readthedocs.io", "readthedocs.org",
    # AI / ML & model hubs
    "huggingface.co", "hf.co", "anthropic.com", "claude.ai",
    "openai.com", "chatgpt.com", "oaiusercontent.com",
    "deepmind.com", "deepmind.google", "mistral.ai", "cohere.com",
    "perplexity.ai", "groq.com", "together.ai", "replicate.com", "ollama.com",
    "kaggle.com", "wandb.ai", "pytorch.org", "onnxruntime.ai",
    # Cloud, CDN, DNS & infrastructure
    "google.com", "googleapis.com", "googleusercontent.com", "gstatic.com", "g.co",
    "gvt1.com", "gvt2.com", "1e100.net", "adtrafficquality.google", "doubleclick.net",
    "gmail.com", "youtube.com", "ytimg.com", "googlevideo.com", "ggpht.com", "android.com", "chromium.org",
    "cloudflare.com", "cloudflare.net", "cloudflare-dns.com", "cloudflareinsights.com",
    "workers.dev", "pages.dev",
    "fastly.com", "fastly.net", "fastly-edge.com", "fastlylb.net",
    "amazonaws.com", "amazon.com", "cloudfront.net",
    "akamai.com", "akamai.net", "akamaiedge.net", "akamaihd.net", "akamaized.net", "edgekey.net", "edgesuite.net",
    "microsoft.com", "azure.com", "live.com", "office.com", "visualstudio.com", "vscode.dev", "bing.com", "msn.com",
    "apple.com", "icloud.com", "cdn-apple.com", "mzstatic.com", "apple-dns.net",
    "jsdelivr.net", "unpkg.com", "cdnjs.com", "gravatar.com", "imgix.net", "cloudinary.com",
    "vercel.com", "vercel.app", "netlify.com", "fly.io", "render.com", "heroku.com",
    "digitalocean.com", "linode.com", "hetzner.com", "hetzner.de", "ovh.net", "vultr.com", "oracle.com", "ibm.com",
    # Networking, VPN, PKI, standards & local zones
    "tailscale.com", "tailscale.io", "ts.net", "wireguard.com", "zerotier.com", "ngrok.com",
    "home.local", "home.arpa",
    "letsencrypt.org", "digicert.com", "sectigo.com", "verisign.com",
    "iana.org", "icann.org", "w3.org", "ietf.org", "rfc-editor.org",
    # Browsers, search & desktop tools
    "mozilla.org", "mozilla.com", "mozilla.net", "firefox.com",
    "brave.com", "brave.software", "vivaldi.com", "opera.com",
    "duckduckgo.com", "kagi.com", "startpage.com", "ecosia.org",
    "obsidian.md", "jetbrains.com", "cursor.sh", "cursor.com", "zed.dev", "neovim.io",
    "alacritty.org", "ghostty.org", "wezfurlong.org", "wttr.in", "t3.codes",
    # SaaS, payments, auth, observability & databases
    "stripe.com", "stripe.network", "stripe.dev", "clerk.com", "clerk.services",
    "auth0.com", "okta.com", "twilio.com", "sendgrid.net", "mailgun.org", "postmarkapp.com",
    "datadoghq.com", "sentry.io", "grafana.com", "prometheus.io", "elastic.co",
    "mongodb.com", "postgresql.org", "redis.io", "sqlite.org", "supabase.co", "supabase.com",
    "firebaseio.com", "firebaseapp.com", "paypal.com", "wise.com", "shopify.com",
    # Collaboration, communication, password managers & media
    "slack.com", "slack-edge.com", "discord.com", "discordapp.com", "discordapp.net", "discord.gg",
    "zoom.us", "notion.so", "linear.app", "figma.com", "miro.com",
    "atlassian.com", "atlassian.net", "jira.com", "confluence.com", "trello.com",
    "dropbox.com", "box.com", "spotify.com", "scdn.co", "netflix.com", "nflxvideo.net",
    "twitch.tv", "ttvnw.net", "pscp.tv", "vimeo.com",
    "reddit.com", "redd.it", "redditstatic.com", "redditmedia.com",
    "ycombinator.com", "lobste.rs", "medium.com", "substack.com", "dev.to", "hashnode.dev",
    "x.com", "twitter.com", "twimg.com", "bsky.app", "bsky.social", "mastodon.social",
    "linkedin.com", "licdn.com", "facebook.com", "fbcdn.net", "instagram.com",
    "whatsapp.com", "whatsapp.net", "signal.org", "telegram.org", "t.me",
    "proton.me", "protonmail.com", "fastmail.com", "hey.com", "tuta.com",
    "1password.com", "bitwarden.com", "keepassxc.org",
    # Knowledge, academia, silicon vendors, gaming & tech news
    "wikipedia.org", "wikimedia.org", "wiktionary.org",
    "arxiv.org", "semanticscholar.org", "ieee.org", "acm.org", "nature.com", "sciencedirect.com", "springer.com",
    "mit.edu", "stanford.edu", "berkeley.edu", "cmu.edu", "ox.ac.uk", "cam.ac.uk",
    "nvidia.com", "amd.com", "intel.com", "qualcomm.com", "arm.com", "raspberrypi.com",
    "steampowered.com", "steamcommunity.com", "steamstatic.com", "valvesoftware.com",
    "epicgames.com", "itch.io", "gog.com",
    "bbc.co.uk", "bbc.com", "nytimes.com", "theguardian.com", "reuters.com", "apnews.com",
    "arstechnica.com", "theverge.com", "wired.com", "lwn.net", "phoronix.com", "slashdot.org",
    "wordpress.com", "wordpress.org", "squarespace.com", "wix.com",
)

# Safe test / documentation C2 domain IOCs (RFC 2606 .invalid + WICAR standard test domain)
SEED_MALICIOUS_DOMAINS: tuple[tuple[str, str, str], ...] = (
    ("malware.wicar.org", "wicar_test", "seed"),
    ("c2-test.hex-sentinel.invalid", "test_c2", "seed"),
    ("evil-dropper.hex-sentinel.invalid", "test_dropper", "seed"),
    ("exfil-sink.hex-sentinel.invalid", "test_exfil", "seed"),
    ("beacon-c2.hex-sentinel.invalid", "test_c2_beacon", "seed"),
    ("phish-lure.hex-sentinel.invalid", "test_phish", "seed"),
    ("cobalt-c2.test.invalid", "test_cobaltstrike", "seed"),
    ("emotet-drop.test.invalid", "test_emotet", "seed"),
)

# Safe RFC 5737 TEST-NET C2 IP IOC examples (never collide with real production hosts)
SEED_MALICIOUS_IPS: tuple[tuple[str, str, str], ...] = (
    ("203.0.113.66", "test_feodo_c2", "seed"),
    ("198.51.100.66", "test_cobaltstrike_c2", "seed"),
    ("192.0.2.66", "test_botnet_c2", "seed"),
    ("198.51.100.250", "test_exfil_c2", "seed"),
)

# Standard EICAR antivirus test file SHA-256 hashes (68-byte canonical + LF/CRLF variants)
EICAR_SHA256 = "275a021bbfb6489e54d471899f7db9d1663fc695ec2fe2a2c4538aabf651fd0f"
SEED_MALICIOUS_HASHES: tuple[tuple[str, str, str], ...] = (
    (EICAR_SHA256, "eicar_test_file", "seed"),
    ("131f95c51cc819465fa1797f6ccacf9d494aaaff46fa3eac73ae63ffbdfd8267", "eicar_test_file_lf", "seed"),
    ("8b3f191819931d1f2cef7289239b5f77c00b079847b9c2636e56854d1e5eff71", "eicar_test_file_crlf", "seed"),
)


def _normalize_ip(ip: str) -> str:
    """Normalize an IPv4/IPv6 string (stripping optional brackets, port, or zone id)."""
    s = (ip or "").strip()
    if not s:
        return ""
    if s.startswith("["):
        if "]:" in s:
            s = s[1:s.index("]:")]
        elif s.endswith("]"):
            s = s[1:-1]
    elif s.count(":") == 1:
        host, port = s.rsplit(":", 1)
        if port.isdigit():
            s = host
    if "%" in s:
        s = s.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(s)
    except ValueError:
        return ""
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return str(addr)


def _is_non_routable_feed_ip(ip_norm: str) -> bool:
    """Reject loopback/RFC1918/Tailscale/multicast/link-local IPs from untrusted public feeds."""
    try:
        addr = ipaddress.ip_address(ip_norm)
    except ValueError:
        return True
    if addr.is_loopback or addr.is_link_local or addr.is_multicast or addr.is_unspecified:
        return True
    return any(addr in net for net in _NON_ROUTABLE_FEED_NETS)


def _normalize_domain(domain: str) -> str:
    """Normalize a DNS hostname (lowercase, strip scheme/port/trailing dot); returns '' if invalid or IP."""
    d = (domain or "").strip().lower()
    if not d:
        return ""
    if "://" in d:
        d = d.split("://", 1)[1].split("/", 1)[0]
    if d.startswith("[") and d.endswith("]"):
        d = d[1:-1]
    if ":" in d and d.count(":") == 1:
        host, port = d.rsplit(":", 1)
        if port.isdigit():
            d = host
    d = d.strip().rstrip(".")
    if not d or len(d) > 253:
        return ""
    # Reject IP literals (IPs belong to check_ip)
    if _normalize_ip(d):
        return ""
    return d


def _is_valid_feed_domain(dom: str) -> bool:
    """Validate a domain imported from external feeds (URLhaus/Tranco)."""
    if not dom or "." not in dom or dom in _PUBLIC_SUFFIX_2LD:
        return False
    if dom in ("localhost", "localhost.localdomain", "broadcasthost", "local"):
        return False
    labels = dom.split(".")
    if len(labels) < 2:
        return False
    return all(_DOMAIN_LABEL_RE.match(lbl) is not None for lbl in labels)


def _is_excluded_urlhaus_domain(dom: str, excluded_domains: set[str] | frozenset[str]) -> bool:
    """Return True if dom or any registrable parent suffix is in excluded_domains."""
    if not dom:
        return True
    if dom in excluded_domains:
        return True
    labels = dom.split(".")
    if len(labels) >= 3:
        for i in range(1, len(labels) - 1):
            parent = ".".join(labels[i:])
            if parent in _PUBLIC_SUFFIX_2LD:
                continue
            if parent in excluded_domains:
                return True
    return False


def _extract_urlhaus_host(line: str) -> str:
    """
    Safely extract a candidate hostname or IP from a URLhaus feed line.

    Supports:
    - Full URL lines (`http://185.220.101.44/drop.sh`, `https://evil-c2-drop.xyz:8443/bin`)
      parsed via `urllib.parse.urlsplit`
    - Hosts-file lines (`0.0.0.0 evil.xyz`, `127.0.0.1\\tmalware.xyz`)
    - Bare domain or IP lines (`185.220.101.44`, `evil-c2-drop.xyz`)
    """
    raw = (line or "").strip()
    if not raw or raw[0] in ("#", "!", ";"):
        return ""

    if "://" in raw:
        token = raw.split()[0]
        try:
            parsed = urllib.parse.urlsplit(token)
            host = parsed.hostname or ""
        except ValueError:
            return ""
        return host.strip().rstrip(".").lower()

    cleaned = raw.split("#", 1)[0].strip()
    if not cleaned:
        return ""
    parts = cleaned.split()
    if len(parts) >= 2 and _normalize_ip(parts[0]):
        cand = parts[1]
    elif len(parts) == 1:
        cand = parts[0]
    else:
        return ""

    if "/" in cand or (":" in cand and not _normalize_ip(cand)):
        try:
            parsed = urllib.parse.urlsplit(f"http://{cand}")
            host = parsed.hostname or ""
        except ValueError:
            return ""
        return host.strip().rstrip(".").lower()

    return cand.strip().rstrip(".").lower()


def parse_urlhaus_text(
    text: str,
    excluded_domains: set[str] | frozenset[str] = URLHAUS_EXCLUDED_DOMAINS,
) -> tuple[list[str], list[str], int]:
    """
    Parse URLhaus feed text (URLs, hostfile lines, or bare domains/IPs) into
    `(malicious_domains, malicious_ips, excluded_shared_count)`.

    Filters out non-routable/public-DNS IPs and any domain matching `excluded_domains`
    (exact or registrable parent) so shared platforms never poison the domain blocklist.
    """
    domains: list[str] = []
    ips: list[str] = []
    seen_domains: set[str] = set()
    seen_ips: set[str] = set()
    excluded_shared = 0

    for line in text.splitlines():
        host = _extract_urlhaus_host(line)
        if not host:
            continue

        ip_norm = _normalize_ip(host)
        if ip_norm:
            if (
                ip_norm in seen_ips
                or _is_non_routable_feed_ip(ip_norm)
                or ip_norm in _BENIGN_PUBLIC_RESOLVER_IPS
            ):
                continue
            seen_ips.add(ip_norm)
            ips.append(ip_norm)
            continue

        dom = _normalize_domain(host)
        if not dom or dom in seen_domains or not _is_valid_feed_domain(dom):
            continue
        if _is_excluded_urlhaus_domain(dom, excluded_domains):
            excluded_shared += 1
            continue
        seen_domains.add(dom)
        domains.append(dom)

    return domains, ips, excluded_shared


def _download_bytes(url: str, timeout: float = 15.0, max_bytes: int = MAX_FEED_BYTES) -> bytes:
    """Download a feed URL with strict timeout and byte-size cap."""
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "hex-sentinel/1.0 (+offline-threat-intel-sync)",
            "Accept": "*/*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        chunks: list[bytes] = []
        total = 0
        while True:
            buf = resp.read(65536)
            if not buf:
                break
            total += len(buf)
            if total > max_bytes:
                raise ValueError(f"Feed exceeded {max_bytes} byte safety limit")
            chunks.append(buf)
        return b"".join(chunks)


class ThreatIntelDB:
    """
    Offline-at-runtime local threat-intelligence database with O(1) in-memory lookups.

    Runtime check methods (`check_domain`, `check_ip`, `check_sha256`, `stats`) perform
    zero SQLite queries and zero network calls.
    """

    def __init__(self, db_path: Optional[Path] = None):
        self.db_path = Path(db_path) if db_path is not None else DEFAULT_INTEL_DB
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.db_path), check_same_thread=False)

        # O(1) in-memory lookup sets
        self._benign_domains: set[str] = set()
        self._mal_domains: set[str] = set()
        self._mal_ips: set[str] = set()
        self._mal_hashes: set[str] = set()

        # Lightweight metadata maps (Tranco benign rows omitted from override dict to keep RAM <10 MB)
        self._benign_meta: dict[str, tuple[int, str]] = {}
        self._mal_domain_meta: dict[str, tuple[str, str]] = {}
        self._mal_ip_meta: dict[str, tuple[str, str]] = {}
        self._mal_hash_meta: dict[str, tuple[str, str]] = {}

        self._init_schema()
        self._load_builtin_seed()
        self._reload_cache()

    def close(self) -> None:
        with self._lock:
            try:
                self.conn.close()
            except Exception:
                pass

    def __enter__(self) -> "ThreatIntelDB":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _init_schema(self) -> None:
        with self._lock:
            self.conn.executescript("""
                CREATE TABLE IF NOT EXISTS benign_domains (
                    domain TEXT PRIMARY KEY,
                    rank INTEGER,
                    source TEXT
                );
                CREATE TABLE IF NOT EXISTS malicious_domains (
                    domain TEXT PRIMARY KEY,
                    family TEXT,
                    source TEXT,
                    updated_ts REAL
                );
                CREATE TABLE IF NOT EXISTS malicious_ips (
                    ip TEXT PRIMARY KEY,
                    family TEXT,
                    source TEXT,
                    updated_ts REAL
                );
                CREATE TABLE IF NOT EXISTS malicious_hashes (
                    sha256 TEXT PRIMARY KEY,
                    family TEXT,
                    source TEXT,
                    updated_ts REAL
                );
            """)
            self.conn.commit()

    def _load_builtin_seed(self) -> None:
        now = time.time()
        with self._lock:
            self.conn.executemany(
                "INSERT OR IGNORE INTO benign_domains(domain, rank, source) VALUES (?, ?, ?)",
                [(dom, idx + 1, "seed") for idx, dom in enumerate(SEED_BENIGN_DOMAINS)],
            )
            self.conn.executemany(
                "INSERT OR IGNORE INTO malicious_domains(domain, family, source, updated_ts) VALUES (?, ?, ?, ?)",
                [(dom, fam, src, now) for dom, fam, src in SEED_MALICIOUS_DOMAINS],
            )
            self.conn.executemany(
                "INSERT OR IGNORE INTO malicious_ips(ip, family, source, updated_ts) VALUES (?, ?, ?, ?)",
                [(ip, fam, src, now) for ip, fam, src in SEED_MALICIOUS_IPS],
            )
            self.conn.executemany(
                "INSERT OR IGNORE INTO malicious_hashes(sha256, family, source, updated_ts) VALUES (?, ?, ?, ?)",
                [(h, fam, src, now) for h, fam, src in SEED_MALICIOUS_HASHES],
            )
            self.conn.commit()

    def _reload_cache(self) -> None:
        """Load SQLite tables into compact O(1) in-memory sets and interned metadata maps."""
        with self._lock:
            benign_set: set[str] = set()
            benign_meta: dict[str, tuple[int, str]] = {}
            for dom, rank, src in self.conn.execute("SELECT domain, rank, source FROM benign_domains"):
                if not dom:
                    continue
                d = dom.lower()
                benign_set.add(d)
                # Omit bulk Tranco metadata from dict so 50k Tranco domains stay ~5.5 MB RAM
                if src != "tranco":
                    benign_meta[d] = (int(rank or 0), sys.intern(src or "seed"))

            tuple_pool: dict[tuple[str, str], tuple[str, str]] = {}

            def _intern_pair(fam: str, src: str) -> tuple[str, str]:
                key = (sys.intern(fam or "unknown"), sys.intern(src or "local"))
                return tuple_pool.setdefault(key, key)

            mal_dom_set: set[str] = set()
            mal_dom_meta: dict[str, tuple[str, str]] = {}
            for dom, fam, src in self.conn.execute("SELECT domain, family, source FROM malicious_domains"):
                if not dom:
                    continue
                d = dom.lower()
                mal_dom_set.add(d)
                mal_dom_meta[d] = _intern_pair(fam, src)

            mal_ip_set: set[str] = set()
            mal_ip_meta: dict[str, tuple[str, str]] = {}
            for ip, fam, src in self.conn.execute("SELECT ip, family, source FROM malicious_ips"):
                if not ip:
                    continue
                mal_ip_set.add(ip)
                mal_ip_meta[ip] = _intern_pair(fam, src)

            mal_hash_set: set[str] = set()
            mal_hash_meta: dict[str, tuple[str, str]] = {}
            for sha, fam, src in self.conn.execute("SELECT sha256, family, source FROM malicious_hashes"):
                if not sha:
                    continue
                h = sha.lower()
                mal_hash_set.add(h)
                mal_hash_meta[h] = _intern_pair(fam, src)

            self._benign_domains = benign_set
            self._benign_meta = benign_meta
            self._mal_domains = mal_dom_set
            self._mal_domain_meta = mal_dom_meta
            self._mal_ips = mal_ip_set
            self._mal_ip_meta = mal_ip_meta
            self._mal_hashes = mal_hash_set
            self._mal_hash_meta = mal_hash_meta

    def check_domain(self, domain: str) -> dict:
        """
        Check exact domain and parent registrable suffixes in O(1) memory.

        Malicious matches (exact or subdomain/parent) always override benign parents
        (e.g., `evil.github.com` returns malicious even though `github.com` is benign).
        """
        dom = _normalize_domain(domain)
        if not dom:
            return {"verdict": "unknown", "source": "", "detail": ""}

        labels = dom.split(".")
        candidates: list[str] = [dom]
        if len(labels) >= 3:
            for i in range(1, len(labels) - 1):
                cand = ".".join(labels[i:])
                if cand in _PUBLIC_SUFFIX_2LD:
                    continue
                candidates.append(cand)

        # 1. Check malicious across all candidate suffixes FIRST (malicious overrides benign)
        mal_domains = self._mal_domains
        mal_meta = self._mal_domain_meta
        for cand in candidates:
            if cand in mal_domains:
                fam, src = mal_meta.get(cand, ("malicious", "local"))
                detail = f"{fam} ({cand})" if cand != dom else fam
                return {"verdict": "malicious", "source": src, "detail": detail}

        # 2. Check benign across exact domain and parent registrable suffixes
        benign_domains = self._benign_domains
        benign_meta = self._benign_meta
        for cand in candidates:
            if cand in benign_domains:
                meta = benign_meta.get(cand)
                if meta is not None:
                    rank, src = meta
                    detail = f"rank={rank} match={cand}" if rank > 0 else f"match={cand}"
                else:
                    src = "tranco"
                    detail = f"tranco_top50k match={cand}"
                return {"verdict": "benign", "source": src, "detail": detail}

        return {"verdict": "unknown", "source": "", "detail": ""}

    def check_ip(self, ip: str) -> dict:
        """Check IPv4/IPv6 address against local malicious C2 IP set in O(1) memory."""
        ip_norm = _normalize_ip(ip)
        if not ip_norm:
            return {"verdict": "unknown", "source": "", "detail": ""}
        if ip_norm in self._mal_ips:
            fam, src = self._mal_ip_meta.get(ip_norm, ("malicious_ip", "local"))
            return {"verdict": "malicious", "source": src, "detail": fam}
        return {"verdict": "unknown", "source": "", "detail": ""}

    def check_sha256(self, sha256_hex: str) -> dict:
        """Check SHA-256 hex digest against local malicious hash set in O(1) memory."""
        h = (sha256_hex or "").strip().lower()
        if not h:
            return {"verdict": "unknown", "source": "", "detail": ""}
        if h in self._mal_hashes:
            fam, src = self._mal_hash_meta.get(h, ("malicious_hash", "local"))
            return {"verdict": "malicious", "source": src, "detail": fam}
        return {"verdict": "unknown", "source": "", "detail": ""}

    def add_custom_ioc(self, kind: str, value: str, family: str = "custom") -> dict:
        """Add a custom IOC or benign override to SQLite and immediately update O(1) cache."""
        k = (kind or "").strip().lower()
        fam = (family or "custom").strip() or "custom"
        now = time.time()

        with self._lock:
            if k in ("domain", "malicious_domain"):
                dom = _normalize_domain(value)
                if not dom:
                    raise ValueError(f"Invalid domain: {value!r}")
                self.conn.execute(
                    "INSERT OR REPLACE INTO malicious_domains(domain, family, source, updated_ts) VALUES (?, ?, ?, ?)",
                    (dom, fam, "custom", now),
                )
                self.conn.commit()
                self._mal_domains.add(dom)
                self._mal_domain_meta[dom] = (sys.intern(fam), "custom")
                return {"kind": "malicious_domain", "value": dom, "family": fam}

            if k in ("benign_domain", "benign"):
                dom = _normalize_domain(value)
                if not dom:
                    raise ValueError(f"Invalid domain: {value!r}")
                self.conn.execute(
                    "INSERT OR REPLACE INTO benign_domains(domain, rank, source) VALUES (?, ?, ?)",
                    (dom, 0, "custom"),
                )
                self.conn.commit()
                self._benign_domains.add(dom)
                self._benign_meta[dom] = (0, "custom")
                return {"kind": "benign_domain", "value": dom, "family": fam}

            if k in ("ip", "malicious_ip"):
                ip_norm = _normalize_ip(value)
                if not ip_norm:
                    raise ValueError(f"Invalid IP address: {value!r}")
                self.conn.execute(
                    "INSERT OR REPLACE INTO malicious_ips(ip, family, source, updated_ts) VALUES (?, ?, ?, ?)",
                    (ip_norm, fam, "custom", now),
                )
                self.conn.commit()
                self._mal_ips.add(ip_norm)
                self._mal_ip_meta[ip_norm] = (sys.intern(fam), "custom")
                return {"kind": "malicious_ip", "value": ip_norm, "family": fam}

            if k in ("hash", "sha256", "malicious_hash"):
                h = (value or "").strip().lower()
                if not _SHA256_RE.match(h):
                    raise ValueError(f"Invalid SHA-256 hex digest: {value!r}")
                self.conn.execute(
                    "INSERT OR REPLACE INTO malicious_hashes(sha256, family, source, updated_ts) VALUES (?, ?, ?, ?)",
                    (h, fam, "custom", now),
                )
                self.conn.commit()
                self._mal_hashes.add(h)
                self._mal_hash_meta[h] = (sys.intern(fam), "custom")
                return {"kind": "malicious_hash", "value": h, "family": fam}

            raise ValueError(f"Unsupported IOC kind: {kind!r} (expected domain|benign_domain|ip|sha256)")

    def _sync_feodo(self, timeout: float) -> dict:
        try:
            raw = _download_bytes(FEODO_FEED_URL, timeout=timeout)
            text = raw.decode("utf-8", errors="ignore")
            now = time.time()
            rows: list[tuple[str, str, str, float]] = []
            seen: set[str] = set()
            for line in text.splitlines():
                line = line.split("#", 1)[0].strip()
                if not line:
                    continue
                ip_norm = _normalize_ip(line)
                if (
                    not ip_norm
                    or ip_norm in seen
                    or _is_non_routable_feed_ip(ip_norm)
                    or ip_norm in _BENIGN_PUBLIC_RESOLVER_IPS
                ):
                    continue
                seen.add(ip_norm)
                rows.append((ip_norm, "feodo_c2", "feodotracker", now))
            with self._lock:
                self.conn.execute("DELETE FROM malicious_ips WHERE source = 'feodotracker'")
                self.conn.executemany(
                    "INSERT OR IGNORE INTO malicious_ips(ip, family, source, updated_ts) VALUES (?, ?, ?, ?)",
                    rows,
                )
                self.conn.commit()
            return {"ok": True, "count": len(rows), "error": None}
        except Exception as exc:
            return {"ok": False, "count": 0, "error": f"{type(exc).__name__}: {exc}"}

    def _urlhaus_excluded_domains(self) -> set[str]:
        """Combine static shared-hosting exclusions with benign_domains top-1000 + seed/custom."""
        excluded = set(URLHAUS_EXCLUDED_DOMAINS)
        with self._lock:
            cur = self.conn.execute(
                "SELECT domain FROM benign_domains "
                "WHERE (rank > 0 AND rank <= ?) OR source IN ('seed', 'custom')",
                (URLHAUS_BENIGN_TOP_RANK_GUARD,),
            )
            for (dom,) in cur:
                if dom:
                    excluded.add(dom.lower())
        return excluded

    def _sync_urlhaus(self, timeout: float) -> dict:
        candidate_urls = (URLHAUS_FEED_URL,) + tuple(
            u for u in URLHAUS_FALLBACK_URLS if u != URLHAUS_FEED_URL
        )
        raw: Optional[bytes] = None
        last_exc: Optional[Exception] = None
        used_url = URLHAUS_FEED_URL

        for url in candidate_urls:
            used_url = url
            try:
                raw = _download_bytes(url, timeout=timeout)
                head = raw[:128].decode("utf-8", errors="ignore").lstrip().lower()
                if head.startswith(("<!doctype html", "<html")):
                    raise ValueError(f"Unexpected HTML response from {url}")
                break
            except Exception as exc:
                last_exc = exc
                raw = None

        if raw is None:
            err = f"{type(last_exc).__name__}: {last_exc}" if last_exc is not None else "UnknownError"
            return {
                "ok": False,
                "count": 0,
                "domains": 0,
                "ips": 0,
                "excluded_shared": 0,
                "error": err,
            }

        try:
            text = raw.decode("utf-8", errors="ignore")
            excluded = self._urlhaus_excluded_domains()
            domains, ips, excluded_shared = parse_urlhaus_text(text, excluded_domains=excluded)
            now = time.time()
            dom_rows = [(dom, "urlhaus", "urlhaus", now) for dom in domains]
            ip_rows = [(ip, "urlhaus_ip", "urlhaus", now) for ip in ips]
            with self._lock:
                self.conn.execute("DELETE FROM malicious_domains WHERE source = 'urlhaus'")
                self.conn.executemany(
                    "INSERT OR IGNORE INTO malicious_domains(domain, family, source, updated_ts) VALUES (?, ?, ?, ?)",
                    dom_rows,
                )
                self.conn.execute("DELETE FROM malicious_ips WHERE source = 'urlhaus'")
                self.conn.executemany(
                    "INSERT OR IGNORE INTO malicious_ips(ip, family, source, updated_ts) VALUES (?, ?, ?, ?)",
                    ip_rows,
                )
                self.conn.commit()
            return {
                "ok": True,
                "count": len(dom_rows) + len(ip_rows),
                "domains": len(dom_rows),
                "ips": len(ip_rows),
                "excluded_shared": excluded_shared,
                "feed_url": used_url,
                "error": None,
            }
        except Exception as exc:
            return {
                "ok": False,
                "count": 0,
                "domains": 0,
                "ips": 0,
                "excluded_shared": 0,
                "error": f"{type(exc).__name__}: {exc}",
            }

    def _sync_tranco(self, timeout: float, max_domains: int = TRANCO_MAX_DOMAINS) -> dict:
        try:
            raw = _download_bytes(TRANCO_FEED_URL, timeout=timeout)
            rows: list[tuple[str, int, str]] = []
            seen: set[str] = set()
            with zipfile.ZipFile(io.BytesIO(raw)) as zf:
                names = zf.namelist()
                if not names:
                    raise ValueError("Empty Tranco zip archive")
                csv_name = next((n for n in names if n.lower().endswith(".csv")), names[0])
                with zf.open(csv_name, "r") as member:
                    reader = csv.reader(io.TextIOWrapper(member, encoding="utf-8", errors="ignore"))
                    for rec in reader:
                        if len(rows) >= max_domains:
                            break
                        if len(rec) < 2:
                            continue
                        try:
                            rank = int(rec[0].strip())
                        except ValueError:
                            continue
                        dom = _normalize_domain(rec[1])
                        if not dom or dom in seen or not _is_valid_feed_domain(dom):
                            continue
                        seen.add(dom)
                        rows.append((dom, rank, "tranco"))
            with self._lock:
                self.conn.execute("DELETE FROM benign_domains WHERE source = 'tranco'")
                self.conn.executemany(
                    "INSERT OR IGNORE INTO benign_domains(domain, rank, source) VALUES (?, ?, ?)",
                    rows,
                )
                self.conn.commit()
            return {"ok": True, "count": len(rows), "error": None}
        except Exception as exc:
            return {"ok": False, "count": 0, "error": f"{type(exc).__name__}: {exc}"}

    def sync_feeds(self, timeout: float = 15.0) -> dict:
        """
        Download and parse public free feeds (Feodo Tracker, URLhaus, Tranco top 50k).

        Each feed handles network/timeout/parse errors cleanly without raising, so offline
        execution never crashes and partial syncs preserve all valid local indicators.
        """
        # Sync Tranco first so benign_domains top-1000 is populated before URLhaus
        # shared-hosting/top-benign exclusion runs, and Feodo before URLhaus so
        # Feodo C2 IP attribution takes precedence on overlap.
        tranco_res = self._sync_tranco(timeout=timeout, max_domains=TRANCO_MAX_DOMAINS)
        feodo_res = self._sync_feodo(timeout=timeout)
        urlhaus_res = self._sync_urlhaus(timeout=timeout)
        self._reload_cache()
        feeds = {
            "feodo": feodo_res,
            "urlhaus": urlhaus_res,
            "tranco": tranco_res,
        }
        return {
            "ok": any(r["ok"] for r in feeds.values()),
            "feeds": feeds,
            "stats": self.stats(),
        }

    def stats(self) -> dict:
        """Return in-memory indicator counts."""
        return {
            "benign_domains": len(self._benign_domains),
            "malicious_domains": len(self._mal_domains),
            "malicious_ips": len(self._mal_ips),
            "malicious_hashes": len(self._mal_hashes),
        }
