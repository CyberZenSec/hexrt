#!/usr/bin/python3
"""Dynamic Hexagon NPU sleep guard for systemd-logind PrepareForSleep.

Holds a systemd-logind sleep `delay` inhibitor lock. Right before suspend,
dynamically discovers every systemd user `.service` outside `session.slice`
that currently holds `/dev/fastrpc-cdsp*` open (excluding read-only `hexstat`),
stops them so CDSP/CXSD/AOSD/DDR reach full SoC power collapse during deep
sleep, and starts those exact units back up on resume.
"""
from __future__ import annotations

import json
import logging
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [hex-npu-sleep-guard] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("hex-npu-sleep-guard")

UID = os.getuid()
RUNTIME_DIR = Path(os.environ.get("XDG_RUNTIME_DIR", f"/run/user/{UID}"))
STATE_FILE = RUNTIME_DIR / "hex-npu-sleep-guard.paused.json"
SELF_UNIT = "hex-npu-sleep-guard.service"
SKIP_COMMS = {"hexstat"}
CDSP_PREFIX = "/dev/fastrpc-cdsp"


def make_user_service_re(uid: int = UID) -> re.Pattern[str]:
    """Match any user systemd `.service` outside `session.slice`."""
    return re.compile(
        rf"user@{uid}\.service/(?!session\.slice/)(?:[^/]+/)*([^/\s]+\.service)$"
    )


USER_SERVICE_RE = make_user_service_re(UID)


def extract_user_service(cgroup_text: str, uid: int = UID) -> str | None:
    pattern = USER_SERVICE_RE if uid == UID else make_user_service_re(uid)
    for line in cgroup_text.splitlines():
        m = pattern.search(line.strip())
        if m:
            unit = m.group(1)
            if unit != SELF_UNIT:
                return unit
    return None


def discover_cdsp_services(
    proc_root: str = "/proc", uid: int = UID
) -> tuple[list[str], list[str]]:
    """Return (sorted_user_services, non_service_warnings) holding /dev/fastrpc-cdsp*."""
    services: set[str] = set()
    non_services: list[str] = []

    for entry in os.scandir(proc_root):
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if proc_root == "/proc" and pid == os.getpid():
            continue
        try:
            st = os.stat(entry.path)
            if proc_root == "/proc" and st.st_uid != uid:
                continue
            comm = Path(entry.path, "comm").read_text().strip()
            if comm in SKIP_COMMS:
                continue

            holds_cdsp = False
            fd_dir = os.path.join(entry.path, "fd")
            for fd_entry in os.scandir(fd_dir):
                try:
                    target = os.readlink(fd_entry.path)
                except OSError:
                    continue
                if target.startswith(CDSP_PREFIX):
                    holds_cdsp = True
                    break

            if not holds_cdsp:
                continue

            cgroup = Path(entry.path, "cgroup").read_text().strip()
            matched_unit = extract_user_service(cgroup, uid=uid)
            if matched_unit:
                services.add(matched_unit)
            elif "session.slice/" not in cgroup:
                non_services.append(f"pid={pid}({comm})")
        except OSError:
            continue

    return sorted(services), non_services


def unit_is_active_or_activating(unit: str) -> bool:
    res = subprocess.run(
        ["systemctl", "--user", "is-active", "--quiet", unit],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if res.returncode == 0:
        return True
    res2 = subprocess.run(
        ["systemctl", "--user", "show", "-p", "ActiveState", "--value", unit],
        capture_output=True,
        text=True,
    )
    return res2.stdout.strip() in {"active", "activating", "reloading"}


def save_paused(units: list[str], state_file: Path = STATE_FILE) -> None:
    tmp = state_file.with_suffix(".tmp")
    tmp.write_text(json.dumps({"units": units, "ts": time.time()}))
    tmp.replace(state_file)


def load_paused(state_file: Path = STATE_FILE) -> list[str]:
    try:
        data = json.loads(state_file.read_text())
        return [u for u in data.get("units", []) if isinstance(u, str) and u.endswith(".service")]
    except (OSError, ValueError):
        return []


class SleepGuard:
    def __init__(self) -> None:
        from gi.repository import Gio, GLib

        self._Gio = Gio
        self._GLib = GLib
        self.bus = Gio.bus_get_sync(Gio.BusType.SYSTEM, None)
        self.inhibit_fd: int | None = None
        self.recent_units: list[str] = []
        self.recent_ts: float = 0.0
        self.loop = GLib.MainLoop()

    def acquire_lock(self) -> None:
        if self.inhibit_fd is not None:
            return
        try:
            params = self._GLib.Variant(
                "(ssss)",
                (
                    "sleep",
                    "hex-npu-sleep-guard",
                    "Release Hexagon CDSP FastRPC sessions before suspend",
                    "delay",
                ),
            )
            ret, fd_list = self.bus.call_with_unix_fd_list_sync(
                "org.freedesktop.login1",
                "/org/freedesktop/login1",
                "org.freedesktop.login1.Manager",
                "Inhibit",
                params,
                self._GLib.VariantType("(h)"),
                self._Gio.DBusCallFlags.NONE,
                5000,
                None,
                None,
            )
            fd_idx = ret.unpack()[0]
            self.inhibit_fd = fd_list.steal_fds()[fd_idx]
            log.info("Acquired systemd-logind sleep delay lock (fd=%d)", self.inhibit_fd)
        except Exception as exc:
            log.error("Failed to acquire sleep delay lock: %s", exc)

    def release_lock(self) -> None:
        if self.inhibit_fd is not None:
            fd = self.inhibit_fd
            self.inhibit_fd = None
            try:
                os.close(fd)
            except OSError:
                pass
            log.info("Released sleep delay lock (fd=%d)", fd)

    def handle_before_sleep(self) -> None:
        t0 = time.monotonic()
        try:
            units, non_services = discover_cdsp_services()
            merged: set[str] = set(units)
            # Cover rapid back-to-back suspend before recently resumed units open /dev/fastrpc-cdsp
            if self.recent_units and (time.monotonic() - self.recent_ts) < 45.0:
                for u in self.recent_units:
                    if unit_is_active_or_activating(u):
                        merged.add(u)
            # Preserve any already-paused list from an aborted/interrupted cycle
            merged.update(load_paused())

            to_stop = sorted(merged)
            if non_services:
                log.warning(
                    "Non-service PIDs holding /dev/fastrpc-cdsp (left untouched): %s",
                    ", ".join(non_services),
                )

            if to_stop:
                save_paused(to_stop)
                log.info("Stopping %d NPU service(s) before sleep: %s", len(to_stop), ", ".join(to_stop))
                try:
                    subprocess.run(
                        ["systemctl", "--user", "stop", *to_stop],
                        timeout=4.0,
                        check=False,
                    )
                except subprocess.TimeoutExpired:
                    log.warning("Timed out waiting for systemctl --user stop; proceeding to sleep")

                # Wait briefly for FastRPC FDs to drain so CDSP drops HAP votes before suspend
                deadline = time.monotonic() + 0.6
                while time.monotonic() < deadline:
                    rem, _ = discover_cdsp_services()
                    if not rem:
                        break
                    time.sleep(0.05)

                elapsed_ms = (time.monotonic() - t0) * 1000.0
                log.info("Pre-sleep CDSP release completed in %.0f ms", elapsed_ms)
            else:
                log.info("No active user NPU services holding /dev/fastrpc-cdsp")
        finally:
            self.release_lock()

    def handle_after_sleep(self) -> None:
        self.acquire_lock()
        units = load_paused()
        try:
            STATE_FILE.unlink(missing_ok=True)
        except OSError:
            pass
        if units:
            self.recent_units = units
            self.recent_ts = time.monotonic()
            log.info("Resuming %d NPU service(s) after wake: %s", len(units), ", ".join(units))
            subprocess.run(
                ["systemctl", "--user", "start", "--no-block", *units],
                check=False,
            )

    def on_prepare_for_sleep(
        self,
        _conn: object,
        _sender: str,
        _obj_path: str,
        _iface: str,
        _signal_name: str,
        params: object,
    ) -> None:
        sleeping = bool(params.unpack()[0])  # type: ignore[attr-defined]
        if sleeping:
            self.handle_before_sleep()
        else:
            self.handle_after_sleep()

    def run(self) -> None:
        from gi.repository import GLibUnix

        self.acquire_lock()
        self.bus.signal_subscribe(
            "org.freedesktop.login1",
            "org.freedesktop.login1.Manager",
            "PrepareForSleep",
            "/org/freedesktop/login1",
            None,
            self._Gio.DBusSignalFlags.NONE,
            self.on_prepare_for_sleep,
        )

        def _stop(*_args: object) -> bool:
            self.release_lock()
            self.loop.quit()
            return False

        for sig in (signal.SIGTERM, signal.SIGINT):
            GLibUnix.signal_add(self._GLib.PRIORITY_DEFAULT, sig, _stop)
        log.info("Watching PrepareForSleep for dynamic /dev/fastrpc-cdsp* user services")
        self.loop.run()


def main() -> int:
    if "--list" in sys.argv:
        units, non_services = discover_cdsp_services()
        print("Detected user NPU services:", ", ".join(units) if units else "(none)")
        if non_services:
            print("Non-service PIDs:", ", ".join(non_services))
        return 0
    SleepGuard().run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
