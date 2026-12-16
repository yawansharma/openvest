"""Join the FastSAM chunks of each walk into captures/walks/<w>/sam_labels.npz.  usage: sam_merge.py"""
import os, glob, numpy as np
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "captures", "walks") + "/"
for w in sorted(os.listdir(W)):
    n = sum(1 for l in open(W + w + "/decisions.jsonl") if '"mark"' not in l); parts = sorted(glob.glob(W + w + "/samparts/[0-9]*[0-9].npz"))
    if not parts: continue
    d = np.concatenate([np.load(p)["lab"] for p in parts])
    if len(d) != n: print("INCOMPLETE", w, len(d), "of", n); continue
    np.savez_compressed(W + w + "/sam_labels.tmp.npz", lab=d); os.replace(W + w + "/sam_labels.tmp.npz", W + w + "/sam_labels.npz"); print("ok", w, n, os.path.getsize(W + w + "/sam_labels.npz") // 1024, "KB")
