"""Join the RAFT-Stereo chunks of each walk into captures/walks/<w>/depth_cache_raft.npz (same format and version stamp as the stereo cache).  usage: raft_merge.py"""
import os, sys, glob, json, hashlib, numpy as np
H = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(H, "..", "captures", "walks") + "/"
ver = hashlib.md5(open(os.path.join(H, "..", "nav", "depth.py"), "rb").read()).hexdigest()[:8]
for w in sorted(os.listdir(W)):
    n = sum(1 for l in open(W + w + "/decisions.jsonl") if '"mark"' not in l); parts = sorted(glob.glob(W + w + "/raftparts/[0-9]*[0-9].npz"))
    if not parts: continue
    d = np.concatenate([np.load(p)["depth"] for p in parts])
    if len(d) != n: print("INCOMPLETE", w, len(d), "of", n); continue
    np.savez(W + w + "/depth_cache_raft.tmp.npz", depth=d, ver=ver); os.replace(W + w + "/depth_cache_raft.tmp.npz", W + w + "/depth_cache_raft.npz"); print("ok", w, n)
