#!/usr/bin/env bash
# Pair + trust + connect a Bluetooth headset (put it in pairing mode first) and let services use PipeWire at boot.
# Usage: ./06_pair_bluetooth_audio.sh [name-substring, default "My Earbuds"]
set -euo pipefail
NAME="${1:-OnePlus Buds 3}"
sudo loginctl enable-linger "$USER"                    # PipeWire user session starts at boot, no login needed
timeout 25 bluetoothctl --timeout 20 scan on >/dev/null 2>&1 || true
MAC=$(bluetoothctl devices | grep -i "$NAME" | head -1 | awk '{print $2}')
[ -n "$MAC" ] || { echo "'$NAME' not found - is it in pairing mode?"; exit 1; }
bluetoothctl pair "$MAC" || true; bluetoothctl trust "$MAC"; bluetoothctl connect "$MAC"
echo "Connected $MAC. Test: espeak-ng --stdout 'hello' | XDG_RUNTIME_DIR=/run/user/\$(id -u) pw-play -"
