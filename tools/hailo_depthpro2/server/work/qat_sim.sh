#!/bin/bash
# qat_sim.sh <name>: <name>.onnx (retrained) -> parse, recipe p9 in the simulator, score on the 48 unseen pictures
n=$1; export CUDA_VISIBLE_DEVICES= ; ../venv/bin/python parse2.py $n.onnx ${n}_in.har > parse_$n.log 2>&1; [ -f ${n}_in.har ] || { echo "PARSE FAILED" >> $n.log; exit 1; }
../venv/bin/python sweep.py $n p9.txt 1 > $n.log 2>&1; ../venv/bin/python score_holdout.py score $n depthpro2s_256x192.onnx holdout.npz > hold_$n.log 2>&1; echo FINISHED >> hold_$n.log
