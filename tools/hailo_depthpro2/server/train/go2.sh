#!/bin/bash
# varied pictures: once with the 8-bit recipe, once with 16 bits in the last layers and the class-token path
cd /var/tmp/dp2s_dp2s/train
until grep -q GET-END photos/get.log; do sleep 3; done
[ -s extra.npz ] && ! grep -q FAILED photos/get.log || { echo "GO FAILED photos"; exit 1; }
C="rot=rotn seed=0 lr=1e-4 steps=8000 batch=32 noise=0.1 gpu_gb=14 extra=extra.npz frac=0.5"
./run.sh 1 varied $C & ./run.sh 0 varied_w16 $C 'wide=^head|^b\d+\.(n1p|n2p|fc1p|gelup)' & wait; echo GO-END
