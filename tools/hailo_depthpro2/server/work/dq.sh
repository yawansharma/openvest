#!/bin/bash
# dq.sh <name> <card> [<training run>]: (wait for the run, export, parse,) quantise with recipe p9 and dark range pictures, then test and compile together
W=/var/tmp/dp2s_dp2s; cd $W/work; n=$1; P=$W/venv/bin/python; T=$W/train
if [ -n "$3" ]; then
  until grep -q "DONE runs/$3" $T/runs/$3.log; do kill -0 $(cat $T/runs/$3.pid) 2>/dev/null || { sleep 2; grep -q "DONE runs/$3" $T/runs/$3.log && break; echo "Q3 FAILED training"; tail -3 $T/runs/$3.log; exit 1; }; sleep 3; done; date +%T; echo TRAINED
  ( cd $T; CUDA_VISIBLE_DEVICES= PYTHONPATH=$T/onnxsite env/bin/python tools/hailo_depthpro2/export_qat.py runs/$3/best.pt $W/work/$n.onnx $W/work/holdout.npz $W/work/ref_holdout.npy ) > export_$n.log 2>&1 && [ -s $n.onnx ] || { echo "Q3 FAILED export"; tail -c 600 export_$n.log; exit 1; }
  tail -1 export_$n.log; CUDA_VISIBLE_DEVICES= $P parse2.py $n.onnx ${n}_in.har > parse_$n.log 2>&1; [ -s ${n}_in.har ] || { echo "Q3 FAILED parse"; exit 1; }
fi
SP=$(ls -d $W/venv/lib/python3*/site-packages); export LD_LIBRARY_PATH=$(ls -d $SP/nvidia/*/lib | tr "\n" ":") TF_FORCE_GPU_ALLOW_GROWTH=true CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2 TMPDIR=$W/work/tmp_$n; mkdir -p $TMPDIR hef_$n
date +%T; echo "QUANTISING $n card $2"; $P sweep_dk.py $n p9.txt 1 > $n.log 2>&1 & p=$!
until grep -aq "^QUANTISED" $n.log; do kill -0 $p 2>/dev/null || { grep -aq "^QUANTISED" $n.log && break; echo "Q3 FAILED quantise"; tail -c 600 $n.log; exit 1; }; sleep 3; done; date +%T; echo QUANTISED
( while kill -0 $p 2>/dev/null; do sleep 2; done; $P emu_collapse.py $n > emu_$n.log 2>&1; $P score_holdout.py score $n depthpro2s_256x192.onnx holdout.npz > hold_$n.log 2>&1 ) &
ln -sf ../${n}_q.har hef_$n/; echo COMPILING
( cd hef_$n; CUDA_VISIBLE_DEVICES= $P ../hef2.py $n $n ../x_fast.txt; ls -la $n.hef; echo CHAIN END ) > hef_$n.log 2>&1; date +%T; echo Q3-END
