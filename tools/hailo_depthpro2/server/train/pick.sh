#!/bin/bash
cd /var/tmp/dp2s_dp2s/train; export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4; mkdir -p blame; i=0
for a in rf0:rf0.pt rf1:rf1.pt varied:runs/varied/best.pt vw_best:runs/varied_w16/best.pt vw_last:runs/varied_w16/last.pt; do i=$((i+1)); s=0; [ ${a%%:*} = rf1 ] && s=1
CUDA_VISIBLE_DEVICES=$((i%2)) env/bin/python tools/hailo_depthpro2/qat.py small.npz blame/p_${a%%:*} rot=rotn seed=$s start=${a#*:} gpu_gb=3 blame=0/1 jobs=pick.tsv reps=8 > blame/p_${a%%:*}.log 2>&1 & done; wait; echo PICK-END > blame/pick.done
