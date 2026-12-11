#!/usr/bin/env bash
# Check both cameras are detected and can capture a frame.
set -uo pipefail
OUT="${1:-$(dirname "$0")/../captures/verify}"; mkdir -p "$OUT"
rpicam-hello --list-cameras 2>&1 | grep -E "^[0-9] :|No cameras" || true
n=$(rpicam-hello --list-cameras 2>&1 | grep -cE "^[0-9] : imx219")
[ "$n" -eq 2 ] || { echo "FAIL: found $n/2 IMX219 cameras"; exit 1; }
for i in 0 1; do
  rpicam-still --camera "$i" -n -t 500 --width 1640 --height 1232 -o "$OUT/cam$i.jpg" >/dev/null 2>&1 \
    && echo "cam$i OK -> $OUT/cam$i.jpg" || { echo "FAIL: capture cam$i"; exit 1; }
done
echo "PASS"
