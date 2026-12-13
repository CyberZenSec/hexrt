#!/usr/bin/env bash
# install-sentinel-ebpf.sh — Install and start the least-privilege hex-sentinel CO-RE eBPF + Live DNS sensor
set -euo pipefail

ROOT="${HEXRT_ROOT:-$HOME/Work/hexrt}"

install -m 0644 "${ROOT}/services/hex-sentinel-sensor.service" /etc/systemd/system/hex-sentinel-sensor.service
systemctl daemon-reload
systemctl enable --now hex-sentinel-sensor.service
echo "[OK] Enabled & started hex-sentinel-sensor.service (CO-RE eBPF LSM + live systemd-resolved DNS)"

if [[ "${1:-}" == "--reset-cdsp" ]] && [[ -w /sys/class/remoteproc/remoteproc1/state ]]; then
    echo stop > /sys/class/remoteproc/remoteproc1/state || true
    sleep 0.5
    echo start > /sys/class/remoteproc/remoteproc1/state
    echo "[OK] Reset Qualcomm CDSP remoteproc1 cleanly"
fi
