#!/bin/bash
# stage 2 (20-core machine): FastSAM labels for every walk, then score every method.  Log: ~/openvest_offline/stage2.log
cd ~/openvest_offline; R=~/openvest_offline/raft/rvenv/bin; P="$R/python -I"
PRI=$(ls captures/walks | grep -E "^20261212_|135830_walk-9"); ALL=$(ls captures/walks)
echo "== depth compare (no segments)"; 
for m in banet_kitti hitnet; do echo "$PRI" | xargs -P 10 -I{} $P tools/raft_compare.py $m {} | grep -E "^ok|rror"; done
echo "$ALL" | xargs -P 10 -I{} $P tools/raft_compare.py banet_sf {} | grep -E "^ok|rror"
echo "== fastsam"; TORCH_THREADS=1 $P tools/sam_labels.py tools/jobs_sam.txt 20 2>&1 | tail -3
$P tools/sam_merge.py 2>&1 | tail -3
echo "== segment rule"
for m in sgbm_seg raft_seg banet_sf_seg banet_kitti_seg hitnet_seg; do echo "$PRI" | xargs -P 10 -I{} $P tools/raft_compare.py $m {} | grep -E "^ok|rror"; done
echo STAGE2DONE
