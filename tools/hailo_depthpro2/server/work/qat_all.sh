#!/bin/bash
# qat_all.sh <name>: <name>.onnx -> parse, quantise with recipe p9, then score (simulator, 48 unseen pictures) and compile at the same time
cd /var/tmp/dp2s_dp2s/work; n=$1; P=/var/tmp/dp2s_dp2s/venv/bin/python; export CUDA_VISIBLE_DEVICES=
$P parse2.py $n.onnx ${n}_in.har > parse_$n.log 2>&1; [ -f ${n}_in.har ] || { echo "PARSE FAILED" > $n.log; exit 1; }
$P sweep.py $n p9.txt 1 > $n.log 2>&1 & q=$!
while ! grep -aq QUANTISED $n.log 2>/dev/null; do kill -0 $q 2>/dev/null || { echo "QUANTISE FAILED" >> $n.log; exit 1; }; sleep 3; done
mkdir -p hef_$n; cd hef_$n; ln -sf ../${n}_q.har .; $P ../hef2.py $n $n ../x_fast.txt > ../hef_$n.log 2>&1 & h=$!
cd /var/tmp/dp2s_dp2s/work; wait $q; nice -n 5 $P score_holdout.py score $n depthpro2s_256x192.onnx holdout.npz > hold_$n.log 2>&1; wait $h; ls -la hef_$n/$n.hef >> hef_$n.log 2>&1; echo "CHAIN END" >> hef_$n.log
