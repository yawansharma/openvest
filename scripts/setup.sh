#!/usr/bin/env bash
# One-shot provisioning of a Raspberry Pi 5 (+ 2x IMX219 + Hailo-8 AI HAT+) so it behaves like the reference vest Pi.
# Usage:  git clone <repo> ~/navigation && cd ~/navigation && git checkout navigation-prototype && ./scripts/setup.sh
# Options: --earbuds "<name>"  also pair a Bluetooth headset (put it in pairing mode first)
# Safe to re-run. A reboot is needed after the first run (camera overlays, Hailo driver); the nav service then starts by itself.
set -euo pipefail
cd "$(dirname "$0")/.."
EARBUDS=""; [ "${1:-}" = "--earbuds" ] && EARBUDS="${2:-}"
echo "== 1/6 packages";            ./scripts/00_install_deps.sh
echo "== 2/6 cameras (config.txt)"; sudo ./scripts/01_setup_cameras.sh --no-reboot
echo "== 3/6 Hailo-8 software";    ./scripts/04_setup_hailo.sh || echo "!! Hailo setup failed (is the AI HAT+ seated? see docs/SETUP.md) - continuing"
echo "== 4/6 models";              ./scripts/07_fetch_models.sh || echo "!! model download failed - fusion option will be unavailable, the rest works"
echo "== 5/6 navigation service";  ./scripts/05_install_nav_service.sh || true
if [ -n "$EARBUDS" ]; then echo "== 6/6 earbuds"; ./scripts/06_pair_bluetooth_audio.sh "$EARBUDS" || echo "!! pairing failed - run scripts/06 again with the headset in pairing mode"; else echo "== 6/6 earbuds skipped (run ./scripts/06_pair_bluetooth_audio.sh \"<name>\")"; fi
echo
echo "Done. NEXT: sudo reboot, then:  ./scripts/02_verify_cameras.sh   and   python3 -m nav.selftest (after 'sudo systemctl stop nav')"
echo "Then open http://$(hostname).local:8080  -> /level (stand on flat floor), /record, /calibrate (only if the camera rig differs from the reference one)."
