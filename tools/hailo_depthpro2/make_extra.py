#!/usr/bin/env python3
"""Varied public photos for qat.py's extra=: cropped to 4:3 and shrunk to 320x240, packed like make_train.py does.  No labels are used, only the pictures.
usage: python -I make_extra.py <out.npz> <folder>:<how many> [<folder>:<how many> ...]"""
import sys, os, numpy as np, cv2, multiprocessing as mp
cv2.setNumThreads(1)
def one(f):
    im = cv2.imread(f)
    if im is None or min(im.shape[:2]) < 190: return None
    h, w = im.shape[:2]; cw, ch = (w, w * 3 // 4) if w * 3 <= h * 4 else (h * 4 // 3, h); y, x = (h - ch) // 2, (w - cw) // 2; im = im[y:y + ch, x:x + cw]
    if im.reshape(-1, 3).std(0).mean() < 12: return None          # nearly empty picture
    return cv2.imencode(".jpg", cv2.resize(im, (320, 240), interpolation=cv2.INTER_AREA if cw > 320 else cv2.INTER_CUBIC), [1, 95])[1].tobytes()
if __name__ == "__main__":
    fs = []
    for a in sys.argv[2:]:
        d, n = a.rsplit(":", 1); q = sorted(os.path.join(r, f) for r, _, k in os.walk(d) for f in k if f.lower().endswith(".jpg")); pick = np.random.default_rng(0).permutation(len(q))[:int(n)]; fs += [q[i] for i in pick]; print(d, len(q), "found", len(pick), "picked")
    with mp.Pool(16) as p: out = [b for b in p.map(one, fs, chunksize=64) if b]
    np.savez(sys.argv[1], blob=np.frombuffer(b"".join(out), np.uint8), off=np.cumsum([0] + [len(b) for b in out])); print(len(out), "pictures packed")
