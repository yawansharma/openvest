#!/bin/bash
# blame.sh <name> : which spots gain most from 16 bits; 4 parts, 2 per card
cd /var/tmp/dp2s_dp2s/train; mkdir -p blame; export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
until env/bin/python -c "import torch,timm,cv2;assert torch.cuda.is_available()" 2>/dev/null; do grep -q FAILED go.log && exit 1; sleep 3; done
for i in 0 1 2 3; do CUDA_VISIBLE_DEVICES=$((i%2)) env/bin/python tools/hailo_depthpro2/qat.py small.npz blame/$1 rot=rotn seed=$2 start=$1.pt calib=128 gpu_gb=3 blame=$i/4 > blame/$1_$i.log 2>&1 & done; wait; echo BLAME-ALL-END > blame/$1.done
