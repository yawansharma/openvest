#!/usr/bin/env bash
# Install navigation service (starts at boot). Replaces camera-server at boot; calibration mode:
#   sudo systemctl stop nav && sudo systemctl start camera-server   (then browse :8080/calibrate)
set -euo pipefail
SRC="$(cd "$(dirname "$0")/.." && pwd)"
sudo apt-get install -y espeak-ng alsa-utils >/dev/null
U="${SUDO_USER:-$USER}"; UID_N="$(id -u "$U")"
sed "s#/home/admin/navigation#$SRC#g; s#^User=.*#User=$U#; s#user@1000#user@$UID_N#g; s#/run/user/1000#/run/user/$UID_N#g" "$SRC/nav/nav.service" | sudo tee /etc/systemd/system/nav.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl disable --now camera-server 2>/dev/null || true
sudo systemctl enable --now nav
echo "nav service running. Debug UI: http://$(hostname).local:8080"
