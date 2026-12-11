#!/usr/bin/env bash
# Install + enable the camera web server as a systemd service (port 8080). Needs sudo.
set -euo pipefail
SRC="$(cd "$(dirname "$0")/../server" && pwd)"
sed "s#/home/admin/navigation/server#$SRC#g; s#^User=.*#User=${SUDO_USER:-$USER}#" "$SRC/camera-server.service" | sudo tee /etc/systemd/system/camera-server.service >/dev/null
sudo apt-get install -y avahi-daemon >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable --now camera-server
echo "Open http://$(hostname).local:8080"
