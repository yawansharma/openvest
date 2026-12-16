"""Join the chunks of one matcher into captures/walks/<w>/depth_cache_<method>.npz (same format and version stamp as the stereo cache).  usage: matcher_merge.py <method>"""
import os, sys, glob, hashlib, numpy as np
M = sys.argv[1]; H = os.path.dirname(os.path.abspath(__file__)); W = os.path.join(H, "..", "captures", "walks") + "/"
ver = hashlib.md5(open(os.path.join(H, "..", "nav", "depth.py"), "rb").read()).hexdigest()[:8]
for w in sorted(os.listdir(W)):
    n = sum(1 for l in open(W + w + "/decisions.jsonl") if '"mark"' not in l); parts = sorted(glob.glob(W + w + "/%sparts/[0-9]*[0-9].npz" % M))
    if not parts: continue
    d = np.concatenate([np.load(p)["depth"] for p in parts])
    if len(d) != n: print("INCOMPLETE", w, len(d), "of", n); continue
    np.savez(W + w + "/depth_cache_%s.tmp.npz" % M, depth=d, ver=ver); os.replace(W + w + "/depth_cache_%s.tmp.npz" % M, W + w + "/depth_cache_%s.npz" % M); print("ok", M, w, n)
