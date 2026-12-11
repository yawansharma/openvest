#!/usr/bin/env bash
# Configure a Raspberry Pi 5 so two IMX219 cameras (CAM0 + CAM1) load on every boot.
# Idempotent: safe to run repeatedly. Backs up config.txt once. Needs sudo.
# Usage: sudo ./01_setup_cameras.sh [--no-reboot]
set -euo pipefail

CFG=/boot/firmware/config.txt
[ -f "$CFG" ] || CFG=/boot/config.txt
[ "$(id -u)" -eq 0 ] || { echo "Run with sudo"; exit 1; }
grep -q "Raspberry Pi 5" /proc/device-tree/model 2>/dev/null || echo "WARNING: not a Pi 5; overlay params may differ"

[ -f "$CFG.navigation.bak" ] || cp "$CFG" "$CFG.navigation.bak"

# Disable firmware autodetect so it can't double-load an overlay.
if grep -q '^camera_auto_detect=' "$CFG"; then
  sed -i 's/^camera_auto_detect=.*/camera_auto_detect=0/' "$CFG"
else
  echo 'camera_auto_detect=0' >> "$CFG"
fi

# Pi 5: 'cam0' selects CAM0; no parameter = CAM1.
add_line() { grep -qxF "$1" "$CFG" || printf '%s\n' "$1" >> "$CFG"; }
grep -q '^# navigation: stereo IMX219' "$CFG" || printf '\n# navigation: stereo IMX219\n' >> "$CFG"
add_line 'dtoverlay=imx219,cam0'
add_line 'dtoverlay=imx219'

echo "Updated $CFG (backup: $CFG.navigation.bak)"
if [ "${1:-}" != "--no-reboot" ]; then echo "Reboot required: sudo reboot"; fi
