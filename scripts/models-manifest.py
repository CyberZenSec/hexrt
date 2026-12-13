#!/usr/bin/env python3
"""Model integrity manifest for the hexrt models/ tree.

Computes a deterministic manifest of regular files under a root directory
(default: <repo>/models), including size and SHA-256 for each file.

Modes:
  (default)  Print a human-readable listing (one line per file).
  --json     Print the manifest JSON to stdout; does not write anything.
  --update   Atomically write the manifest to --manifest FILE.
  --check    Recompute and compare against the stored manifest; exit 0 if
             clean, 1 on drift (added / removed / changed paths).

Only Python 3.11+ stdlib is used. Progress output goes to stderr so that
--json remains clean on stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = 1
CHUNK = 1 << 20  # 1 MiB


def is_temp_name(name: str) -> bool:
    """True for editor/atomic-write temp files: *.tmp and dotfiles."""
    return name.endswith(".tmp") or name.startswith(".")


def collect_files(root: Path) -> list[Path]:
    """Walk root, returning regular files (symlinks skipped), sorted by
    relative POSIX path."""
    files: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        # Keep walking deterministic even though we sort at the end.
        dirnames.sort()
        for name in sorted(filenames):
            if name == "manifest.json":
                continue
            if is_temp_name(name):
                continue
            path = Path(dirpath) / name
            if path.is_symlink():
                continue
            if not path.is_file():
                continue
            files.append(path)
    files.sort(key=lambda p: p.relative_to(root).as_posix())
    return files


def sha256_file(path: Path) -> str:
    """Stream SHA-256 in 1 MiB chunks. Progress goes to stderr only."""
    digest = hashlib.sha256()
    size = 0
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(CHUNK)
            if not chunk:
                break
            digest.update(chunk)
            size += len(chunk)
            print(f"  hashing {path.name} ({size // CHUNK} MiB)", file=sys.stderr)
    return digest.hexdigest()


def build_manifest(root: Path) -> dict:
    """Compute the manifest dict for the given root (no generated_at here:
    only --update sets that)."""
    entries = []
    for path in collect_files(root):
        rel = path.relative_to(root).as_posix()
        size = path.stat().st_size
        print(f"[{rel}] {size} bytes", file=sys.stderr)
        entries.append({"path": rel, "bytes": size, "sha256": sha256_file(path)})
    manifest = {"schema": SCHEMA, "root": root.name, "files": entries}
    return manifest


def cmd_json(root: Path) -> int:
    manifest = build_manifest(root)
    json.dump(manifest, sys.stdout, indent=2)
    sys.stdout.write("\n")
    return 0


def cmd_update(root: Path, manifest_path: Path) -> int:
    manifest = build_manifest(root)
    manifest["generated_at"] = datetime.now(timezone.utc).isoformat()
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(
        dir=str(manifest_path.parent), prefix=".manifest-", suffix=".tmp"
    )
    try:
        with os.fdopen(fd, "w") as fh:
            json.dump(manifest, fh, indent=2)
            fh.write("\n")
        os.replace(tmp, manifest_path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    print(f"wrote {manifest_path} ({len(manifest['files'])} files)", file=sys.stderr)
    return 0


def cmd_check(root: Path, manifest_path: Path) -> int:
    try:
        with open(manifest_path) as fh:
            stored = json.load(fh)
    except FileNotFoundError:
        print(f"no manifest at {manifest_path}; run --update first", file=sys.stderr)
        return 1
    except json.JSONDecodeError as exc:
        print(f"manifest {manifest_path} is not valid JSON: {exc}", file=sys.stderr)
        return 1

    old = {e["path"]: e for e in stored.get("files", [])}
    new_entries = build_manifest(root)
    new = {e["path"]: e for e in new_entries["files"]}

    added = sorted(new.keys() - old.keys())
    removed = sorted(old.keys() - new.keys())
    changed = sorted(
        p
        for p in new.keys() & old.keys()
        if new[p]["sha256"] != old[p]["sha256"]
        or new[p]["bytes"] != old[p]["bytes"]
    )

    # A regenerated timestamp alone is NOT drift.
    if not (added or removed or changed):
        print("manifest clean", file=sys.stderr)
        return 0

    print("drift detected:", file=sys.stderr)
    for p in added:
        print(f"  added:   {p}", file=sys.stderr)
    for p in removed:
        print(f"  removed: {p}", file=sys.stderr)
    for p in changed:
        print(f"  changed: {p}", file=sys.stderr)
    return 1


def human_listing(root: Path) -> int:
    manifest = build_manifest(root)
    for entry in manifest["files"]:
        print(f"{entry['bytes']:>12}  {entry['sha256'][:12]}  {entry['path']}")
    total = sum(e["bytes"] for e in manifest["files"])
    print(f"{len(manifest['files'])} files, {total} bytes total", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    default_root = repo_root / "models"

    parser = argparse.ArgumentParser(
        description="Compute and verify a SHA-256 manifest of model files."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=default_root,
        help=f"Root directory to scan (default: {default_root})",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="Manifest file (default: <root>/manifest.json)",
    )
    parser.add_argument(
        "--update", action="store_true", help="Write the manifest atomically"
    )
    parser.add_argument(
        "--check", action="store_true", help="Verify against the stored manifest"
    )
    parser.add_argument(
        "--json", action="store_true", help="Print manifest JSON to stdout"
    )
    args = parser.parse_args(argv)

    root: Path = args.root
    if not root.is_dir():
        print(f"root not a directory: {root}", file=sys.stderr)
        return 2
    manifest_path: Path = args.manifest or root / "manifest.json"

    modes = [args.update, args.check, args.json]
    if sum(modes) > 1:
        parser.error("--update, --check and --json are mutually exclusive")

    if args.update:
        return cmd_update(root, manifest_path)
    if args.check:
        return cmd_check(root, manifest_path)
    if args.json:
        return cmd_json(root)
    return human_listing(root)


if __name__ == "__main__":
    sys.exit(main())
