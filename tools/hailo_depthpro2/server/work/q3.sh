#!/bin/bash
# q3.sh <name> <card>: on ltrcgpu3, quantise on one card with recipe p9, score in Hailo's simulator beside the compile, compile (one at a time, all cores)
cd /var/tmp/dp2s_dp2s/work; n=$1; P=$PWD/../venv/bin/python; SP=$(ls -d $PWD/../venv/lib/python3*/site-packages)
export LD_LIBRARY_PATH=$(ls -d $SP/nvidia/*/lib | tr "\n" ":") TF_FORCE_GPU_ALLOW_GROWTH=true CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$2
mkdir -p tmp_$n; export TMPDIR=$PWD/tmp_$n; date +%T; echo "QUANTISING $n card $2"
$P sweep.py $n p9.txt 1 > $n.log 2>&1 & p=$!
until grep -aq "^QUANTISED" $n.log; do kill -0 $p 2>/dev/null || { echo "Q3 FAILED quantise"; tail -c 600 $n.log; exit 1; }; sleep 3; done; date +%T; echo QUANTISED
while kill -0 $p 2>/dev/null; do sleep 2; done; $P score_holdout.py score $n depthpro2s_256x192.onnx holdout.npz > hold_$n.log 2>&1 &
mkdir -p hef_$n; ln -sf ../${n}_q.har hef_$n/; exec 9> compile.lock; flock 9; date +%T; echo COMPILING
( cd hef_$n; CUDA_VISIBLE_DEVICES= $P ../hef2.py $n $n ../x_fast.txt; ls -la $n.hef; echo CHAIN END ) > hef_$n.log 2>&1; date +%T; echo Q3-END
