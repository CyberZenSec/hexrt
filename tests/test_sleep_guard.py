"""Unit tests for tools/hex-npu-sleep-guard.py dynamic CDSP service discovery."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "tools" / "hex-npu-sleep-guard.py"
SPEC = importlib.util.spec_from_file_location("hex_npu_sleep_guard", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
guard = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(guard)


def _make_fake_proc_entry(
    proc_root: Path, pid: int, comm: str, cgroup: str, fd_targets: list[str]
) -> None:
    pdir = proc_root / str(pid)
    fddir = pdir / "fd"
    fddir.mkdir(parents=True)
    (pdir / "comm").write_text(comm + "\n")
    (pdir / "cgroup").write_text(cgroup + "\n")
    for idx, target in enumerate(fd_targets):
        os.symlink(target, fddir / str(idx + 3))


def test_extract_user_service_filters_slices_and_self() -> None:
    assert (
        guard.extract_user_service(
            "0::/user.slice/user-1000.slice/user@1000.service/app.slice/qwen-npu.service",
            uid=1000,
        )
        == "qwen-npu.service"
    )
    assert (
        guard.extract_user_service(
            "0::/user.slice/user-1000.slice/user@1000.service/background.slice/custom-npu.service",
            uid=1000,
        )
        == "custom-npu.service"
    )
    assert (
        guard.extract_user_service(
            "0::/user.slice/user-1000.slice/user@1000.service/session.slice/omarchy-hyprland.service",
            uid=1000,
        )
        is None
    )
    assert (
        guard.extract_user_service(
            "0::/user.slice/user-1000.slice/user@1000.service/app.slice/hex-npu-sleep-guard.service",
            uid=1000,
        )
        is None
    )
    assert (
        guard.extract_user_service(
            "0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-kitty-123.scope",
            uid=1000,
        )
        is None
    )


def test_discover_cdsp_services_dynamic_and_safe(tmp_path: Path) -> None:
    proc = tmp_path / "proc"
    proc.mkdir()

    # Standard NPU user services (including a future unknown service)
    _make_fake_proc_entry(
        proc,
        101,
        "llama-server",
        "0::/user.slice/user-1000.slice/user@1000.service/app.slice/qwen-npu.service",
        ["/dev/null", "/dev/fastrpc-cdsp"],
    )
    _make_fake_proc_entry(
        proc,
        102,
        "python",
        "0::/user.slice/user-1000.slice/user@1000.service/app.slice/future-npu.service",
        ["/dev/fastrpc-cdsp-secure"],
    )
    # Read-only hexstat in session.slice must be skipped
    _make_fake_proc_entry(
        proc,
        103,
        "hexstat",
        "0::/user.slice/user-1000.slice/user@1000.service/session.slice/omarchy-hyprland.service",
        ["/dev/fastrpc-cdsp"],
    )
    # Non-NPU service without fastrpc-cdsp FD must be ignored
    _make_fake_proc_entry(
        proc,
        104,
        "pipewire",
        "0::/user.slice/user-1000.slice/user@1000.service/app.slice/pipewire.service",
        ["/dev/snd/controlC0"],
    )
    # Interactive terminal process holding CDSP should warn, not stop a service
    _make_fake_proc_entry(
        proc,
        105,
        "llama-cli",
        "0::/user.slice/user-1000.slice/user@1000.service/app.slice/app-kitty-42.scope",
        ["/dev/fastrpc-cdsp"],
    )

    services, non_services = guard.discover_cdsp_services(proc_root=str(proc), uid=1000)
    assert services == ["future-npu.service", "qwen-npu.service"]
    assert non_services == ["pid=105(llama-cli)"]


def test_save_and_load_paused_roundtrip(tmp_path: Path) -> None:
    state = tmp_path / "paused.json"
    assert guard.load_paused(state) == []
    guard.save_paused(["hex-asr.service", "qwen-npu.service"], state_file=state)
    assert guard.load_paused(state) == ["hex-asr.service", "qwen-npu.service"]
