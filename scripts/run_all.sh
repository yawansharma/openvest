#!/usr/bin/env bash
# Provision a fresh Pi 5: deps -> camera config. Reboot, then run 02_verify_cameras.sh.
set -euo pipefail
D="$(dirname "$0")"
"$D/00_install_deps.sh"
sudo "$D/01_setup_cameras.sh" --no-reboot
echo "Done. Now: sudo reboot ; then ./scripts/02_verify_cameras.sh"
