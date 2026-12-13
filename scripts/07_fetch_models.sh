#!/usr/bin/env bash
# Download the Hailo-8 models the optional depth-fusion mode needs (not stored in git). Idempotent, verifies the checksum.
set -euo pipefail
D="$(cd "$(dirname "$0")/.." && pwd)/models"; mkdir -p "$D"
F="$D/depth_anything_v2_vits.hef"
SHA=366a3a540a62d9b6e9089850250e29fd9cbd7d814139f881ba63d6bb2a6f8b48
URL=https://hailo-model-zoo.s3.eu-west-2.amazonaws.com/ModelZoo/Compiled/v2.20.0/hailo8/depth_anything_v2_vits.hef
if [ -f "$F" ] && echo "$SHA  $F" | sha256sum -c --quiet 2>/dev/null; then echo "depth_anything_v2_vits.hef already present and verified"; exit 0; fi
curl -fL --retry 3 -o "$F.part" "$URL"
echo "$SHA  $F.part" | sha256sum -c --quiet || { rm -f "$F.part"; echo "checksum mismatch - file removed"; exit 1; }
mv "$F.part" "$F"; echo "downloaded $F"
[ -f /usr/share/hailo-models/yolov8s_h8.hef ] || echo "NOTE: /usr/share/hailo-models/yolov8s_h8.hef (detector) comes with the hailo-all package (04_setup_hailo.sh)"
