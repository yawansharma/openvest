#!/bin/bash
# Score the CURRENT code on every recorded walk (frame-level false alarms / misses vs annotations.json). Usage: tools/evalall.sh [label]
cd "$(dirname "$0")/.."
ls -d captures/walks/*/ | xargs -P 1 -I{} sh -c 'nice -n 15 python3 -I tools/replay.py {} --rerun 2>/dev/null | grep "^== \|FRAME SCORE\|sound events\|^FUSION" | tr "\n" " " | sed "s/ *scenario=/ /; s/  RERUN with current code//; s/(tolerance +-3 frames)//"; echo' | sort | sed 's/^== //'
