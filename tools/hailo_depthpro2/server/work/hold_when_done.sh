#!/bin/bash
# score a trial on the 48 unseen pictures as soon as its conversion has been saved
n=$1; P=$(cat $n.pid)
while ! grep -a -q "^QUANTISED" $n.log; do kill -0 $P 2>/dev/null || { echo "TRIAL $n ended before finishing" > hold_$n.log; exit 1; }; sleep 10; done
CUDA_VISIBLE_DEVICES= ../venv/bin/python score_holdout.py score $n depthpro2s_256x192.onnx holdout.npz > hold_$n.log 2>&1
echo "SCORING ENDED" >> hold_$n.log
