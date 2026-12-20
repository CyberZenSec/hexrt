#!/usr/bin/env bash
# install-desktop-integrations.sh — Install hexrt desktop integrations onto Omarchy Linux
# Installs:
#   1. Omarchy Bar Widgets (~/.config/omarchy/plugins/cyberzensec.npu, cyberzensec.sentinel)
#   2. User systemd units (hex-pw-audio, hex-asr, hex-fim, hex-sentinel) into ~/.config/systemd/user/
#   3. Optional udev rule for non-root /dev/fastrpc-adsp access (prints sudo command)
#   4. CLI symlinks into ~/.local/bin/ (hexstat, hex-vsr, hex-mpv-vsr, hex-gamescope, hex-pw-audio, hex-pw-cam, hex-asr-server, hex-captions, hex-omacut, hex-indexd, hex-ocr, hex-bank-run, hex-sentinel, hex-sandbox)
set -euo pipefail

ROOT="${HEXRT_ROOT:-$(git rev-parse --show-toplevel)}"

mkdir -p "${HOME}/.local/bin" "${HOME}/.config/omarchy/plugins" "${HOME}/.config/systemd/user"

# 1. Omarchy bar plugins (NPU monitor + hex-sentinel shield)
for plugin in cyberzensec.npu cyberzensec.sentinel; do
    rm -rf "${HOME}/.config/omarchy/plugins/${plugin}"
    cp -a "${ROOT}/omarchy-plugin/${plugin}" "${HOME}/.config/omarchy/plugins/${plugin}"
    echo "[OK] Installed Omarchy bar plugin -> ~/.config/omarchy/plugins/${plugin}"
done

# 2. User systemd services
for svc in hex-pw-audio.service hex-asr.service hex-tts.service hex-fim.service hex-sentinel.service hex-npu-sleep-guard.service; do
    cp -f "${ROOT}/services/${svc}" "${HOME}/.config/systemd/user/${svc}"
done
echo "[OK] Installed systemd user units -> ~/.config/systemd/user/ (run: systemctl --user daemon-reload)"

# 3. CLI symlinks
ln -sf "${ROOT}/build/hexstat"            "${HOME}/.local/bin/hexstat"
ln -sf "${ROOT}/tools/hex-npu-sleep-guard.py" "${HOME}/.local/bin/hex-npu-sleep-guard"
ln -sf "${ROOT}/build/hex-sandbox"        "${HOME}/.local/bin/hex-sandbox"
ln -sf "${ROOT}/build/hex-llm"            "${HOME}/.local/bin/hex-llm"
ln -sf "${ROOT}/tools/hex-llm-pack.py"    "${HOME}/.local/bin/hex-llm-pack"
ln -sf "${ROOT}/tools/hex-vsr.py"         "${HOME}/.local/bin/hex-vsr"
ln -sf "${ROOT}/tools/hex-mpv-vsr"        "${HOME}/.local/bin/hex-mpv-vsr"
ln -sf "${ROOT}/tools/hex-gliff-upscale"  "${HOME}/.local/bin/hex-gliff-upscale"
ln -sf "${ROOT}/tools/hex-gamescope"      "${HOME}/.local/bin/hex-gamescope"
ln -sf "${ROOT}/tools/hex-pw-audio.py"    "${HOME}/.local/bin/hex-pw-audio"
ln -sf "${ROOT}/tools/hex-pw-cam.py"      "${HOME}/.local/bin/hex-pw-cam"
ln -sf "${ROOT}/build/hex-asr-daemon"     "${HOME}/.local/bin/hex-asr-daemon"
ln -sf "${ROOT}/tools/hex-asr-server.py"  "${HOME}/.local/bin/hex-asr-server"
ln -sf "${ROOT}/tools/hex-tts.py"         "${HOME}/.local/bin/hex-tts"
ln -sf "${ROOT}/tools/hex-voice.py"       "${HOME}/.local/bin/hex-voice"
ln -sf "${ROOT}/tools/hex-captions.py"    "${HOME}/.local/bin/hex-captions"
ln -sf "${ROOT}/tools/hex-omacut.py"      "${HOME}/.local/bin/hex-omacut"
ln -sf "${ROOT}/tools/hex-indexd.py"      "${HOME}/.local/bin/hex-indexd"
ln -sf "${ROOT}/tools/hex-ocr.py"         "${HOME}/.local/bin/hex-ocr"
ln -sf "${ROOT}/tools/hex-bank-run.py"    "${HOME}/.local/bin/hex-bank-run"
ln -sf "${ROOT}/tools/hex-sentinel.py"    "${HOME}/.local/bin/hex-sentinel"
echo "[OK] Linked hexrt CLIs into ~/.local/bin/"

# 4. btop with Hexagon NPU panel
BTOP_BIN="${BTOP_BIN:-${ROOT}/../btop/bin/btop}"
if [ -x "${BTOP_BIN}" ]; then
    ln -sf "$(readlink -f "${BTOP_BIN}")" "${HOME}/.local/bin/btop-npu"
    echo "[OK] Linked NPU-enabled btop -> ~/.local/bin/btop-npu"
fi

echo ""
echo "Optional (requires sudo) to enable non-root /dev/fastrpc-adsp access for Dual-DSP audio VAD:"
echo "  sudo cp ${ROOT}/services/60-fastrpc-adsp.rules /etc/udev/rules.d/ && sudo udevadm control --reload-rules && sudo udevadm trigger"
