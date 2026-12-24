#!/usr/bin/env python3
"""Calibration pictures for quantising Depth Pro 2 S: rectified left frames from recorded walks, uint8 RGB.  usage: make_calib.py [N]
Output: models/depthpro2/calib_<W>x<H>.npz (camera pictures: keep local, never commit)."""
import os, sys, glob, numpy as np, cv2
ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, ROOT)
from nav.depth import StereoDepth
N = int(sys.argv[1]) if len(sys.argv) > 1 else 256; SIZES = [(256, 192), (384, 288), (512, 384), (640, 480)]
sd = StereoDepth(rows=(0.12, 1.0))
files = sorted(glob.glob(ROOT + "/captures/walks/*/left/*.jpg")); pick = [files[i] for i in np.linspace(0, len(files) - 1, N).astype(int)]
out = {s: [] for s in SIZES}
for f in pick:
    g = f.replace("/left/", "/right/"); L = cv2.imread(f); R = cv2.imread(g)
    if L is None or R is None: continue
    L = cv2.resize(L, sd.size) if L.shape[1] != sd.size[0] else L; R = cv2.resize(R, sd.size) if R.shape[1] != sd.size[0] else R
    l, _ = sd.rectify(L, R)
    for s in SIZES: out[s].append(cv2.cvtColor(cv2.resize(l, s, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
for (w, h), a in out.items():
    np.savez(f"{ROOT}/models/depthpro2/calib_{w}x{h}.npz", images=np.stack(a)); print(f"calib_{w}x{h}.npz: {len(a)} pictures out of {len(files)} recorded")
