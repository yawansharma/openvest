#!/usr/bin/env python3
"""Training pictures for the rounding-tolerant retrain: rectified left walk frames, 384x288 JPEG, packed in one .npz.
Every 2nd frame.  Left out: anything within 40 frames of one of the 48 test pictures; five whole walks are kept apart as 'val'.  usage: make_train.py <out.npz>"""
import os, sys, glob, numpy as np, cv2, multiprocessing as mp
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")); sys.path.insert(0, ROOT)
from nav.depth import StereoDepth
cv2.setNumThreads(1); SD = None
def init():
    global SD; SD = StereoDepth(rows=(0.12, 1.0))
def one(f):
    L = cv2.imread(f); R = cv2.imread(f.replace("/left/", "/right/"))
    if L is None or R is None: return None
    if L.shape[1] != SD.size[0]: L, R = cv2.resize(L, SD.size), cv2.resize(R, SD.size)
    l, _ = SD.rectify(L, R); return cv2.imencode(".jpg", cv2.resize(l, (384, 288), interpolation=cv2.INTER_AREA), [1, 95])[1].tobytes()
if __name__ == "__main__":
    files = sorted(glob.glob(ROOT + "/captures/walks/*/left/*.jpg")); n = len(files); test = np.linspace(0, n - 1, 97).astype(int)[1::2]      # same rule as score_holdout.py
    walks = sorted({f.split("/")[-3] for f in files}); val = set(walks[5::11][:5]); walk = [f.split("/")[-3] for f in files]
    near = np.zeros(n, bool)
    for t in test: near[max(0, t - 40):t + 41] = True
    pick = [i for i in range(0, n, 2) if not near[i]]
    with mp.Pool(4, init) as p: out = p.map(one, [files[i] for i in pick], chunksize=32)
    ok = [(b, walk[i] in val) for b, i in zip(out, pick) if b is not None]; off = np.cumsum([0] + [len(b) for b, _ in ok])
    np.savez(sys.argv[1], blob=np.frombuffer(b"".join(b for b, _ in ok), np.uint8), off=off, val=np.array([v for _, v in ok]))
    print(f"{n} frames, {len(ok)} used ({sum(v for _, v in ok)} from {len(val)} walks kept apart), {off[-1]/1e6:.0f} MB")
