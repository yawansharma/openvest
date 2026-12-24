#!/bin/bash
# run.sh <card> <name> <qat options...>: one training run
D=/var/tmp/dp2s_dp2s/train; cd $D; g=$1; n=$2; shift 2
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$g PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
env/bin/python tools/hailo_depthpro2/qat.py small.npz runs/$n gpu_gb=11 "$@" > runs/$n.log 2>&1 & echo $! > runs/$n.pid; wait $!
