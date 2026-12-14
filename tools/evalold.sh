#!/bin/bash
# Frame-level score on the 8 annotated reference walks only (uses the depth cache named by CACHE_TAG). prints: walk false-alarm/missed
cd "$(dirname "$0")/.."
for w in $(ls captures/walks | grep "^20261212"); do
  nice -n 10 python3 -I tools/replay.py captures/walks/$w --rerun 2>/dev/null | grep "FRAME SCORE" | sed "s|^|${w:9:6} |"
done
